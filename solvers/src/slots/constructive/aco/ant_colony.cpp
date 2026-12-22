#include "slots/constructive/aco/ant_colony.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/constructive/aco/params.hpp"
#include "slots/constructive/constructive_state.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/trajectory_improver.hpp"
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::aco {
namespace {

constexpr int INTENSIFIER_STREAM_ID = -1;

struct DeltaRange {
  double min_delta = double(INFINITY);
  double max_delta = -double(INFINITY);
};

// Per-ant mutable state and reusable scratch buffers so OpenMP threads never share or reallocate
// per-slot or per-(exam, slot) arrays across iterations.
class AntWorker {
public:
  // NOLINTBEGIN(*-non-private-*)
  ConstructiveState state;
  Vector<double> slot_weights;
  Vector<double> slot_delta_penalties;
  Vector<SlotId> feasible_slots;
  bool feasible = false;
  // NOLINTEND(*-non-private-*)

  AntWorker(const evaluation::SlotEvaluator& evaluator, uint64_t base_seed, int ant)
      : state(evaluator),
        slot_weights(evaluator.problem()->num_slots, 0.0),
        slot_delta_penalties(evaluator.problem()->num_slots, 0.0),
        random_engine_(make_random_engine(base_seed, ant)) {
    feasible_slots.reserve(evaluator.problem()->num_slots);
  }

  // Selects an available slot in proportion to its normalized weight in `slot_weights`.
  [[nodiscard]] auto sample_slot(Span<const SlotId> available_slots, double total_weight)
      -> SlotId {
    const double threshold = random_double(random_engine_, 0.0, total_weight);
    double cumulative = 0.0;
    for (SlotId slot : available_slots) {
      cumulative += slot_weights[slot];
      if (cumulative > threshold) {
        return slot;
      }
    }
    return available_slots.back();
  }

private:
  std::mt19937 random_engine_;
};

class AntColony {
public:
  AntColony(const evaluation::SlotEvaluator& evaluator, const Params& params, uint64_t base_seed)
      : problem_(*evaluator.problem()),
        params_(params),
        pheromone_(problem_.num_exams, problem_.num_slots, params_.tau_max()),
        intensifier_seed_engine_(make_random_engine(base_seed, INTENSIFIER_STREAM_ID)) {
    if (params_.alpha() > 0.0) {
      alpha_log_pheromone_ = Matrix<double>(
          problem_.num_exams, problem_.num_slots, params_.alpha() * std::log(params_.tau_max())
      );
    }
    if (params_.has_intensifier()) {
      sampler_.emplace(problem_);
    }
    const int num_ants = params_.num_ants();
    workers_.reserve(num_ants);
    for (int ant = 0; ant < num_ants; ++ant) {
      workers_.emplace_back(evaluator, base_seed, ant);
    }
  }

  [[nodiscard]] auto run(SearchRun& run) -> SlotResult {
    const int64_t max_iterations = resolve_optional_limit(params_.num_iterations());

    for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
      if (run.check_budget() || !run_one_iteration(run)) {
        break;
      }
    }
    return run.finalize();
  }

private:
  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  const ProblemData& problem_;
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

  Params params_;
  Matrix<double> pheromone_;
  Matrix<double> alpha_log_pheromone_;
  Vector<AntWorker> workers_;
  std::optional<NeighborhoodSampler> sampler_;
  std::mt19937 intensifier_seed_engine_;

  [[nodiscard]] auto intensify_state(SlotState& state, SearchBudget remaining_budget) -> bool {
    assert(params_.has_intensifier());
    constexpr int UINT32_BIT_WIDTH = 32;
    const auto high = uint64_t(intensifier_seed_engine_());
    const auto low = uint64_t(intensifier_seed_engine_());
    const uint64_t seed = (high << UINT32_BIT_WIDTH) | low;
    return improve_slots_in_place(state, *sampler_, *params_.intensifier(), remaining_budget, seed);
  }

  [[nodiscard]] static auto compute_slot_deltas(
      AntWorker& worker,
      ExamId exam,
      Span<const SlotId> available_slots
  ) -> DeltaRange {
    DeltaRange range;
    for (SlotId slot : available_slots) {
      const double delta = worker.state.delta_penalty(exam, slot);
      worker.slot_delta_penalties[slot] = delta;
      range.min_delta = std::min(range.min_delta, delta);
      range.max_delta = std::max(range.max_delta, delta);
    }
    return range;
  }

  [[nodiscard]] auto compute_log_weights(
      AntWorker& worker,
      ExamId exam,
      Span<const SlotId> available_slots,
      DeltaRange range
  ) const -> std::optional<double> {
    const double alpha = params_.alpha();
    const double beta = params_.beta();
    const double smoothing = params_.heuristic_smoothing();
    const double delta_span = range.max_delta - range.min_delta;
    const double inverse_delta_span = (delta_span > 0.0) ? (1.0 / delta_span) : 0.0;

    auto max_log_weight = -double(INFINITY);
    bool has_nan_weight = false;
    for (SlotId slot : available_slots) {
      const double normalized_delta =
          (delta_span > 0.0)
              ? (worker.slot_delta_penalties[slot] - range.min_delta) * inverse_delta_span
              : 0.0;

      double log_weight = 0.0;
      if (alpha > 0.0) {
        log_weight += alpha_log_pheromone_[exam, slot];
      }
      if (beta > 0.0) {
        log_weight -= beta * std::log(smoothing + normalized_delta);
      }
      if (std::isnan(log_weight)) {
        has_nan_weight = true;
      }
      worker.slot_weights[slot] = log_weight;
      max_log_weight = std::max(max_log_weight, log_weight);
    }
    if (has_nan_weight || !std::isfinite(max_log_weight)) {
      return std::nullopt;
    }
    return max_log_weight;
  }

  [[nodiscard]] static auto assign_uniform_weights(
      AntWorker& worker,
      Span<const SlotId> available_slots
  ) noexcept -> double {
    for (SlotId slot : available_slots) {
      worker.slot_weights[slot] = 1.0;
    }
    return double(available_slots.size());
  }

  // Evaluates each feasible slot using cached `proximity_delta[exam, slot]` plus exact O(|pools|)
  // high-load penalty delta, min-max normalizes deltas to `[0, 1]`, and scores in log-space
  // (`alpha * log(tau) - beta * log(epsilon + delta_tilde)`) with log-sum-exp stabilization.
  [[nodiscard]] auto score_available_slots(
      AntWorker& worker,
      ExamId exam,
      Span<const SlotId> available_slots
  ) const -> double {
    const DeltaRange range = compute_slot_deltas(worker, exam, available_slots);
    const std::optional<double> max_log_weight =
        compute_log_weights(worker, exam, available_slots, range);
    if (!max_log_weight.has_value()) {
      return assign_uniform_weights(worker, available_slots);
    }

    double total_weight = 0.0;
    for (SlotId slot : available_slots) {
      worker.slot_weights[slot] = std::exp(worker.slot_weights[slot] - *max_log_weight);
      total_weight += worker.slot_weights[slot];
    }
    if (!std::isfinite(total_weight) || total_weight <= 0.0) {
      return assign_uniform_weights(worker, available_slots);
    }
    return total_weight;
  }

  [[nodiscard]] auto construct_ant(AntWorker& worker) const -> bool {
    worker.state.reset();
    for (int step = 0; step < problem_.num_exams; ++step) {
      const ExamId exam = worker.state.select_next_exam();
      worker.state.collect_feasible_slots(exam, worker.feasible_slots);
      if (worker.feasible_slots.empty()) {
        return false;
      }
      const double total_weight = score_available_slots(worker, exam, worker.feasible_slots);
      const SlotId slot = worker.sample_slot(worker.feasible_slots, total_weight);
      worker.state.assign(exam, slot, worker.slot_delta_penalties[slot]);
    }
    return true;
  }

  void run_ant_retries(
      AntWorker& worker,
      const SearchRun& run,
      std::atomic<bool>& budget_expired
  ) const {
    worker.feasible = false;
    if (budget_expired.load(std::memory_order_relaxed)) {
      return;
    }
    bool is_feasible = false;
    for (int retry = 0; !is_feasible && retry < params_.max_retries(); ++retry) {
      if (run.is_time_expired()) {
        budget_expired.store(true, std::memory_order_relaxed);
        break;
      }
      is_feasible = construct_ant(worker);
    }
    worker.feasible = is_feasible;
  }

  [[nodiscard]] auto find_best_worker() -> AntWorker* {
    AntWorker* best_worker = nullptr;
    for (AntWorker& worker : workers_) {
      if (!worker.feasible) {
        continue;
      }
      if (best_worker == nullptr || worker.state.penalty() < best_worker->state.penalty()) {
        best_worker = &worker;
      }
    }
    return best_worker;
  }

  void update_pheromone(const Schedule& schedule) {
    const double rho = params_.rho();
    const double retention = 1.0 - rho;
    const double rho_tau_max = rho * params_.tau_max();
    const double rho_tau_min = rho * params_.tau_min();
    const double alpha = params_.alpha();
    for (ExamId exam : problem_.exams()) {
      const SlotId assigned_slot = schedule[exam];
      for (SlotId slot : problem_.feasible_slots_by_exam[exam]) {
        const double deposit = slot == assigned_slot ? rho_tau_max : rho_tau_min;
        const double updated = (retention * pheromone_[exam, slot]) + deposit;
        pheromone_[exam, slot] = updated;
        if (alpha > 0.0) {
          alpha_log_pheromone_[exam, slot] = alpha * std::log(updated);
        }
      }
    }
  }

  [[nodiscard]] auto run_one_iteration(SearchRun& run) -> bool {
    const int workers = std::min(params_.num_workers(), params_.num_ants());
    std::atomic<bool> budget_expired{false};

#pragma omp parallel for schedule(dynamic) if (workers > 1) num_threads(workers)
    for (int ant = 0; ant < params_.num_ants(); ++ant) {
      run_ant_retries(workers_[ant], run, budget_expired);
    }

    if (budget_expired.load(std::memory_order_relaxed)) {
      run.mark_budget_expired();
    }
    AntWorker* best_worker = find_best_worker();
    if (best_worker == nullptr) {
      return !run.stopped_early() && run.step_iteration(false);
    }

    bool improved = false;
    best_worker->state.with_finalized_state([&](SlotState& final_state) -> void {
      if (params_.has_intensifier() && !run.stopped_early()) {
        const std::optional<SearchBudget> sub_budget = run.remaining_budget();
        if (!sub_budget.has_value() || intensify_state(final_state, *sub_budget)
            || run.is_time_expired()) {
          run.mark_budget_expired();
        }
      }

      improved = run.record_candidate(final_state);
      if (!run.stopped_early()) {
        update_pheromone(final_state.assigned_slots());
      }
    });
    if (run.stopped_early()) {
      if (improved) {
        (void)run.step_iteration(true);
      }
      return false;
    }
    return run.step_iteration(improved);
  }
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
  SearchRun run(budget, callback);
  return AntColony(evaluator, params, base_seed).run(run);
}

}  // namespace cetp::slots::aco
