#include "slots/aco/ant_colony.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <ranges>
#include <tuple>
#include <utility>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/aco/params.hpp"
#include "slots/constructive/common/constructive_state.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/trajectory_intensifier.hpp"
#include "utils/limits.hpp"
#include "utils/math.hpp"
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::aco {
namespace {

// Dedicated RNG stream ID disjoint from ant worker stream IDs `[0, num_ants)`.
constexpr int INTENSIFIER_STREAM_ID = -1;

// Conservative natural-log bounds inside IEEE-754 double range (~[-708, 709]) so direct
// multiplication of `tau^alpha * (epsilon + delta_tilde)^-beta` cannot overflow or underflow.
constexpr double DIRECT_WEIGHT_MIN_LOG = -500.0;
constexpr double DIRECT_WEIGHT_MAX_LOG = 500.0;

[[nodiscard]] auto can_use_direct_weights(const Params& params) noexcept -> bool {
  const auto in_range = [](double log_value) noexcept -> bool {
    return log_value >= DIRECT_WEIGHT_MIN_LOG && log_value <= DIRECT_WEIGHT_MAX_LOG;
  };
  const double alpha_log_min =
      params.alpha() > 0.0 ? params.alpha() * std::log(params.tau_min()) : 0.0;
  const double alpha_log_max =
      params.alpha() > 0.0 ? params.alpha() * std::log(params.tau_max()) : 0.0;
  const double beta_log_min =
      params.beta() > 0.0 ? -params.beta() * std::log(1.0 + params.heuristic_smoothing()) : 0.0;
  const double beta_log_max =
      params.beta() > 0.0 ? -params.beta() * std::log(params.heuristic_smoothing()) : 0.0;
  return in_range(alpha_log_min) && in_range(alpha_log_max) && in_range(beta_log_min)
         && in_range(beta_log_max) && in_range(alpha_log_min + beta_log_min)
         && in_range(alpha_log_max + beta_log_max);
}

struct DeltaRange {
  double min_delta = +INF;
  double max_delta = -INF;
};

// Per-ant mutable state and reusable scratch buffers so OpenMP threads never share or reallocate
// per-slot or per-(exam, slot) arrays across iterations.
class AntWorker {
public:
  AntWorker(const evaluation::SlotEvaluator& evaluator, uint64_t base_seed, int ant)
      : state_(evaluator),
        slot_weights_(evaluator.problem()->slots.count(), 0.0),
        slot_delta_penalties_(evaluator.problem()->slots.count(), 0.0),
        random_engine_(make_random_engine(base_seed, ant)) {
    feasible_slots_.reserve(evaluator.problem()->slots.count());
  }

  [[nodiscard]] auto is_feasible() const noexcept -> bool { return is_feasible_; }
  [[nodiscard]] auto penalty() const noexcept -> double { return state_.penalty(); }

  template <typename Callback>
  void with_finalized_state(Callback&& callback) {
    state_.with_finalized_state(std::forward<Callback>(callback));
  }

  void run_retries(
      const Params& params,
      const Matrix<double>& pheromone_weights,
      bool use_direct_weights,
      const SearchRun& search_run,
      std::atomic<bool>& budget_expired
  ) {
    is_feasible_ = false;
    bool has_feasible_schedule = false;
    for (int retry = 0; !has_feasible_schedule && retry < params.max_retries(); ++retry) {
      if (search_run.is_time_expired()) {
        budget_expired.store(true, std::memory_order_relaxed);
        break;
      }
      has_feasible_schedule = construct(params, pheromone_weights, use_direct_weights);
    }
    is_feasible_ = has_feasible_schedule;
  }

private:
  // Selects a feasible slot in proportion to its normalized weight in `slot_weights_`.
  [[nodiscard]] auto sample_slot(Span<const SlotId> feasible_slots, double total_weight) noexcept
      -> SlotId {
    assert(!feasible_slots.empty());
    assert(total_weight > 0.0);
    const double threshold = random_double(random_engine_, 0.0, total_weight);
    double cumulative = 0.0;
    for (SlotId slot : feasible_slots) {
      cumulative += slot_weights_[slot];
      if (cumulative > threshold) {
        return slot;
      }
    }
    return feasible_slots.back();
  }

  [[nodiscard]] auto compute_slot_deltas(ExamId exam, Span<const SlotId> feasible_slots) noexcept
      -> DeltaRange {
    DeltaRange range;
    for (SlotId slot : feasible_slots) {
      const double delta = state_.delta_penalty(exam, slot);
      slot_delta_penalties_[slot] = delta;
      range.min_delta = std::min(range.min_delta, delta);
      range.max_delta = std::max(range.max_delta, delta);
    }
    return range;
  }

  // Scores each feasible slot from its min-max normalized penalty delta in `[0, 1]`,
  // storing selection weights in `slot_weights_` and returning their sum.
  [[nodiscard]] auto score_feasible_slots(
      ExamId exam,
      Span<const SlotId> feasible_slots,
      const Params& params,
      const Matrix<double>& pheromone_weights,
      bool use_direct_weights
  ) noexcept -> double {
    const DeltaRange range = compute_slot_deltas(exam, feasible_slots);
    const double alpha = params.alpha();
    const double beta = params.beta();
    const double smoothing = params.heuristic_smoothing();
    const double delta_span = range.max_delta - range.min_delta;
    const double inverse_delta_span = delta_span > 0.0 ? 1.0 / delta_span : 0.0;
    const auto normalized_delta = [&](SlotId slot) noexcept -> double {
      return delta_span > 0.0 ? (slot_delta_penalties_[slot] - range.min_delta) * inverse_delta_span
                              : 0.0;
    };

    // Fast path: evaluate tau^alpha / (epsilon + delta_tilde)^beta directly within safe bounds.
    if (use_direct_weights) {
      double total_weight = 0.0;
      for (SlotId slot : feasible_slots) {
        const double pheromone_weight = alpha > 0.0 ? pheromone_weights[exam, slot] : 1.0;
        const double weight =
            beta > 0.0 ? pheromone_weight / power(smoothing + normalized_delta(slot), beta)
                       : pheromone_weight;
        slot_weights_[slot] = weight;
        total_weight += weight;
      }
      return total_weight;
    }

    // Fallback: evaluate in log-space with log-sum-exp stabilization to avoid overflow/underflow.
    auto max_log_weight = -INF;
    for (SlotId slot : feasible_slots) {
      double log_weight = alpha > 0.0 ? pheromone_weights[exam, slot] : 0.0;
      if (beta > 0.0) {
        log_weight -= beta * std::log(smoothing + normalized_delta(slot));
      }
      slot_weights_[slot] = log_weight;
      max_log_weight = std::max(max_log_weight, log_weight);
    }
    double total_weight = 0.0;
    for (SlotId slot : feasible_slots) {
      const double weight = std::exp(slot_weights_[slot] - max_log_weight);
      slot_weights_[slot] = weight;
      total_weight += weight;
    }
    return total_weight;
  }

  [[nodiscard]] auto construct(
      const Params& params,
      const Matrix<double>& pheromone_weights,
      bool use_direct_weights
  ) -> bool {
    state_.reset();
    for (int step = 0; step < state_.problem().exams.count(); ++step) {
      const ExamId exam = state_.select_next_exam();
      if (exam == INVALID_EXAM) {
        return false;
      }
      state_.collect_feasible_slots(exam, feasible_slots_);
      assert(!feasible_slots_.empty());
      const double total_weight = score_feasible_slots(
          exam, feasible_slots_, params, pheromone_weights, use_direct_weights
      );
      const SlotId slot = sample_slot(feasible_slots_, total_weight);
      state_.assign(exam, slot, slot_delta_penalties_[slot]);
    }
    return true;
  }

  ConstructiveState state_;              // Per-ant Stage-1 constructive state and caches
  Vector<double> slot_weights_;          // Scratch per-slot selection weights (log or direct)
  Vector<double> slot_delta_penalties_;  // Scratch per-slot delta penalties for the active exam
  Vector<SlotId> feasible_slots_;        // Scratch feasible slots for the active exam
  bool is_feasible_ = false;             // True if the latest iteration built a complete schedule
  std::mt19937 random_engine_;           // Independent per-ant RNG stream
};

class AntColony {
public:
  AntColony(const evaluation::SlotEvaluator& evaluator, const Params& params, uint64_t base_seed)
      : problem_(evaluator.problem()),
        params_(params),
        pheromone_(problem_->exams.count(), problem_->slots.count(), params_.tau_max()),
        use_direct_weights_(can_use_direct_weights(params_)),
        intensifier_seed_engine_(make_random_engine(base_seed, INTENSIFIER_STREAM_ID)) {
    if (params_.alpha() > 0.0) {
      const double initial_weight = use_direct_weights_
                                        ? power(params_.tau_max(), params_.alpha())
                                        : params_.alpha() * std::log(params_.tau_max());
      pheromone_weights_ =
          Matrix<double>(problem_->exams.count(), problem_->slots.count(), initial_weight);
    }
    if (params_.has_intensifier()) {
      intensifier_.emplace(*problem_);
    }
    workers_.reserve(params_.num_ants());
    for (int ant = 0; ant < params_.num_ants(); ++ant) {
      workers_.emplace_back(evaluator, base_seed, ant);
    }
  }

  [[nodiscard]] auto run(SearchRun& search_run) -> SlotResult {
    const int64_t max_iterations = resolve_optional_limit(params_.num_iterations());
    for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
      if (search_run.is_budget_expired() || !run_one_iteration(search_run)) {
        break;
      }
    }
    return search_run.finalize();
  }

private:
  [[nodiscard]] auto intensify_state(SlotState& state, SearchBudget remaining_budget) -> bool {
    assert(params_.has_intensifier());
    const uint64_t seed = random_uint64(intensifier_seed_engine_);
    return intensifier_->intensify(state, *params_.intensifier(), remaining_budget, seed);
  }

  [[nodiscard]] auto find_best_worker() noexcept -> AntWorker* {
    auto feasible_workers = workers_ | std::views::filter(&AntWorker::is_feasible);
    const auto best = std::ranges::min_element(feasible_workers, {}, &AntWorker::penalty);
    return best == feasible_workers.end() ? nullptr : &*best;
  }

  void update_pheromone(ScheduleView schedule) noexcept {
    const double rho = params_.rho();
    const double retention = 1.0 - rho;
    const double rho_tau_max = rho * params_.tau_max();
    const double rho_tau_min = rho * params_.tau_min();
    const double alpha = params_.alpha();
    for (ExamId exam : problem_->exams.ids()) {
      const SlotId assigned_slot = schedule[exam];
      for (SlotId slot : problem_->exams.eligible_slots[exam]) {
        const double deposit = slot == assigned_slot ? rho_tau_max : rho_tau_min;
        const double updated = (retention * pheromone_[exam, slot]) + deposit;
        pheromone_[exam, slot] = updated;
        if (alpha > 0.0) {
          pheromone_weights_[exam, slot] =
              use_direct_weights_ ? power(updated, alpha) : alpha * std::log(updated);
        }
      }
    }
  }

  [[nodiscard]] auto run_one_iteration(SearchRun& search_run) -> bool {
    const int num_threads = std::min(params_.num_workers(), params_.num_ants());
    std::atomic<bool> budget_expired{false};

#pragma omp parallel for schedule(dynamic) if (num_threads > 1) num_threads(num_threads)
    for (int ant = 0; ant < params_.num_ants(); ++ant) {
      workers_[ant].run_retries(
          params_, pheromone_weights_, use_direct_weights_, search_run, budget_expired
      );
    }

    if (budget_expired.load(std::memory_order_relaxed)) {
      search_run.mark_budget_expired();
    }
    AntWorker* best_worker = find_best_worker();
    if (best_worker == nullptr) {
      return !search_run.is_stopped_early() && search_run.step_iteration(false);
    }

    bool improved = false;
    best_worker->with_finalized_state([&](SlotState& final_state) -> void {
      if (params_.has_intensifier() && !search_run.is_stopped_early()) {
        const std::optional<SearchBudget> sub_budget = search_run.remaining_budget();
        if (!sub_budget.has_value() || intensify_state(final_state, *sub_budget)
            || search_run.is_time_expired()) {
          search_run.mark_budget_expired();
        }
      }

      improved = search_run.try_update_incumbent(final_state);
      if (!search_run.is_stopped_early()) {
        update_pheromone(final_state.assigned_slots());
      }
    });
    if (search_run.is_stopped_early()) {
      // Advance the iteration count and notify the progress callback
      // of the final incumbent improvement before stopping.
      if (improved) {
        std::ignore = search_run.step_iteration(true);
      }
      return false;
    }
    return search_run.step_iteration(improved);
  }

  const ProblemData* problem_ = nullptr;
  Params params_;
  Matrix<double> pheromone_;                          // Raw MMAS pheromone levels tau[exam, slot]
  Matrix<double> pheromone_weights_;                  // Precomputed tau^alpha or alpha*log(tau)
  bool use_direct_weights_ = false;                   // True if direct weights stay in safe bounds
  Vector<AntWorker> workers_;                         // Reusable per-ant workers (OpenMP pool)
  std::optional<TrajectoryIntensifier> intensifier_;  // Optional local search on iteration best
  std::mt19937 intensifier_seed_engine_;              // Dedicated RNG stream for intensifier seeds
};

}  // namespace

auto solve(
    const ProblemData& problem,
    Params params,
    evaluation::Params evaluation_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  params.validate_stopping(budget, bool(callback));
  const evaluation::SlotEvaluator evaluator(problem, evaluation_params);
  SearchRun search_run(budget, callback);
  return AntColony(evaluator, params, base_seed).run(search_run);
}

}  // namespace cetp::slots::aco
