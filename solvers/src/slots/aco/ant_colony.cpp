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
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::aco {
namespace {

// Dedicated RNG stream ID disjoint from ant worker stream IDs `[0, num_ants)`.
constexpr int INTENSIFIER_STREAM_ID = -1;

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
      const Matrix<double>& alpha_log_pheromone,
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
      has_feasible_schedule = construct(params, alpha_log_pheromone);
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

  [[nodiscard]] auto compute_log_weights(
      ExamId exam,
      Span<const SlotId> feasible_slots,
      DeltaRange range,
      const Params& params,
      const Matrix<double>& alpha_log_pheromone
  ) noexcept -> double {
    const double alpha = params.alpha();
    const double beta = params.beta();
    const double smoothing = params.heuristic_smoothing();
    const double delta_span = range.max_delta - range.min_delta;
    const double inverse_delta_span = (delta_span > 0.0) ? (1.0 / delta_span) : 0.0;

    auto max_log_weight = -INF;
    for (SlotId slot : feasible_slots) {
      const double normalized_delta =
          (delta_span > 0.0) ? (slot_delta_penalties_[slot] - range.min_delta) * inverse_delta_span
                             : 0.0;

      double log_weight = 0.0;
      if (alpha > 0.0) {
        log_weight += alpha_log_pheromone[exam, slot];
      }
      if (beta > 0.0) {
        log_weight -= beta * std::log(smoothing + normalized_delta);
      }
      slot_weights_[slot] = log_weight;
      max_log_weight = std::max(max_log_weight, log_weight);
    }
    return max_log_weight;
  }

  // Evaluates each feasible slot using cached `proximity_delta[exam, slot]` plus exact O(|pools|)
  // high-load penalty delta, min-max normalizes deltas to `[0, 1]`, and scores in log-space
  // (`alpha * log(tau) - beta * log(epsilon + delta_tilde)`) with log-sum-exp stabilization.
  [[nodiscard]] auto score_feasible_slots(
      ExamId exam,
      Span<const SlotId> feasible_slots,
      const Params& params,
      const Matrix<double>& alpha_log_pheromone
  ) noexcept -> double {
    const DeltaRange range = compute_slot_deltas(exam, feasible_slots);
    const double max_log_weight =
        compute_log_weights(exam, feasible_slots, range, params, alpha_log_pheromone);

    double total_weight = 0.0;
    for (SlotId slot : feasible_slots) {
      slot_weights_[slot] = std::exp(slot_weights_[slot] - max_log_weight);
      total_weight += slot_weights_[slot];
    }
    return total_weight;
  }

  [[nodiscard]] auto construct(const Params& params, const Matrix<double>& alpha_log_pheromone)
      -> bool {
    state_.reset();
    for (int step = 0; step < state_.problem().exams.count(); ++step) {
      const ExamId exam = state_.select_next_exam();
      assert(exam != INVALID_EXAM);
      state_.collect_feasible_slots(exam, feasible_slots_);
      if (feasible_slots_.empty()) {
        return false;
      }
      const double total_weight =
          score_feasible_slots(exam, feasible_slots_, params, alpha_log_pheromone);
      const SlotId slot = sample_slot(feasible_slots_, total_weight);
      state_.assign(exam, slot, slot_delta_penalties_[slot]);
    }
    return true;
  }

  ConstructiveState state_;
  Vector<double> slot_weights_;
  Vector<double> slot_delta_penalties_;
  Vector<SlotId> feasible_slots_;
  bool is_feasible_ = false;
  std::mt19937 random_engine_;
};

class AntColony {
public:
  AntColony(const evaluation::SlotEvaluator& evaluator, const Params& params, uint64_t base_seed)
      : problem_(evaluator.problem()),
        params_(params),
        pheromone_(problem_->exams.count(), problem_->slots.count(), params_.tau_max()),
        intensifier_seed_engine_(make_random_engine(base_seed, INTENSIFIER_STREAM_ID)) {
    if (params_.alpha() > 0.0) {
      alpha_log_pheromone_ = Matrix<double>(
          problem_->exams.count(),
          problem_->slots.count(),
          params_.alpha() * std::log(params_.tau_max())
      );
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
    AntWorker* best_worker = nullptr;
    for (AntWorker& worker : workers_ | std::views::filter(&AntWorker::is_feasible)) {
      if (best_worker == nullptr || worker.penalty() < best_worker->penalty()) {
        best_worker = &worker;
      }
    }
    return best_worker;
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
          alpha_log_pheromone_[exam, slot] = alpha * std::log(updated);
        }
      }
    }
  }

  [[nodiscard]] auto run_one_iteration(SearchRun& search_run) -> bool {
    const int num_threads = std::min(params_.num_workers(), params_.num_ants());
    std::atomic<bool> budget_expired{false};

#pragma omp parallel for schedule(dynamic) if (num_threads > 1) num_threads(num_threads)
    for (int ant = 0; ant < params_.num_ants(); ++ant) {
      workers_[ant].run_retries(params_, alpha_log_pheromone_, search_run, budget_expired);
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
      // Advance the iteration count and notify the progress callback of the final incumbent
      // improvement before stopping.
      if (improved) {
        std::ignore = search_run.step_iteration(true);
      }
      return false;
    }
    return search_run.step_iteration(improved);
  }

  const ProblemData* problem_ = nullptr;
  Params params_;
  Matrix<double> pheromone_;
  Matrix<double> alpha_log_pheromone_;
  Vector<AntWorker> workers_;
  std::optional<TrajectoryIntensifier> intensifier_;
  std::mt19937 intensifier_seed_engine_;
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
