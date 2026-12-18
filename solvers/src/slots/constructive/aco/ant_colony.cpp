#include "slots/constructive/aco/ant_colony.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/constructive/aco/params.hpp"
#include "slots/constructive/dsatur/dsatur.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::aco {
namespace {

// Per-ant mutable state and reusable scratch buffers so OpenMP threads never share or reallocate
// per-slot or per-(exam, slot) arrays across iterations.
class AntWorker {
public:
  // NOLINTBEGIN(*-non-private-*)
  SlotState state;
  Matrix<double> proximity_delta;
  Vector<double> slot_weights;
  Vector<double> slot_delta_penalties;
  Vector<int> feasible_slots;
  bool feasible = false;
  // NOLINTEND(*-non-private-*)

  AntWorker(const evaluation::SlotEvaluator& evaluator, uint64_t base_seed, int ant)
      : state(evaluator),
        proximity_delta(evaluator.problem().num_exams, evaluator.problem().num_slots, 0.0),
        slot_weights(evaluator.problem().num_slots, 0.0),
        slot_delta_penalties(evaluator.problem().num_slots, 0.0),
        random_engine_(make_random_engine(base_seed, ant)) {
    feasible_slots.reserve(evaluator.problem().num_slots);
  }

  // Selects an available slot in proportion to its normalized weight in `slot_weights`.
  [[nodiscard]] auto sample_slot(Span<const int> available_slots, double total_weight) -> int {
    const double threshold = random_double(random_engine_, 0.0, total_weight);
    double cumulative = 0.0;
    for (int slot : available_slots) {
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
  AntColony(
      const evaluation::SlotEvaluator& evaluator,
      const Params& params,
      uint64_t base_seed,
      const IterationBestIntensifier& intensifier
  )
      : problem_(evaluator.problem()),
        evaluator_(evaluator),
        params_(params),
        pheromone_(problem_.num_exams, problem_.num_slots, params_.tau_max()),
        intensifier_(&intensifier),
        intensifier_seed_engine_(make_random_engine(base_seed, -1)) {
    const int num_ants = params_.num_ants();
    workers_.reserve(num_ants);
    for (int ant = 0; ant < num_ants; ++ant) {
      workers_.emplace_back(evaluator, base_seed, ant);
    }
  }

  [[nodiscard]] auto run(SearchRun& run) -> SlotResult {
    const int64_t max_iterations = resolve_optional_limit(params_.num_iterations());

    for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
      if (run.check_budget()) {
        break;
      }
      const IterationOutcome outcome = run_one_iteration(run);
      if (outcome.budget_expired) {
        if (outcome.improved) {
          (void)run.step_iteration(true);
        }
        (void)run.check_budget(true);
        break;
      }
      if (!run.step_iteration(outcome.improved)) {
        break;
      }
    }
    return run.finalize();
  }

private:
  struct IterationOutcome {
    bool improved = false;
    bool budget_expired = false;
  };

  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  const ProblemData& problem_;
  const evaluation::SlotEvaluator& evaluator_;
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

  Params params_;
  Matrix<double> pheromone_;
  Vector<AntWorker> workers_;
  const IterationBestIntensifier* intensifier_ = nullptr;
  std::mt19937 intensifier_seed_engine_;

  [[nodiscard]] auto next_intensifier_seed() -> uint64_t {
    constexpr int UINT32_BIT_WIDTH = 32;
    const auto high = uint64_t(intensifier_seed_engine_());
    const auto low = uint64_t(intensifier_seed_engine_());
    return (high << UINT32_BIT_WIDTH) | low;
  }

  // Updates cached incremental proximity deltas for all unassigned conflicting neighbors of `exam`
  // via linear row accumulation (`destination[slot] += weight * decay_row[slot]`).
  void update_proximity_delta(AntWorker& worker, int exam, int assigned_slot) const {
    const Span<const double> decay_row = evaluator_.proximity_penalty_row(assigned_slot);
    const Span<const int> conflict_exams = problem_.conflicts_csr[exam].indices;
    const Span<const double> weights = evaluator_.conflict_weights(exam);
    const int num_slots = problem_.num_slots;

    for (int neighbor_index = 0; neighbor_index < conflict_exams.size(); ++neighbor_index) {
      const int neighbor = conflict_exams[neighbor_index];
      if (worker.state.assigned_slot(neighbor) != -1) {
        continue;
      }
      const double weight = weights[neighbor_index];
      Span<double> destination = worker.proximity_delta.row(neighbor);
      for (int slot = 0; slot < assigned_slot; ++slot) {
        destination[slot] += weight * decay_row[slot];
      }
      for (int slot = assigned_slot + 1; slot < num_slots; ++slot) {
        destination[slot] += weight * decay_row[slot];
      }
    }
  }

  // Evaluates each feasible slot using cached `proximity_delta[exam, slot]` plus exact O(|pools|)
  // high-load penalty delta, min-max normalizes deltas to `[0, 1]`, and scores in log-space
  // (`alpha * log(tau) - beta * log(epsilon + delta_tilde)`) with log-sum-exp stabilization.
  [[nodiscard]] auto score_available_slots(
      AntWorker& worker,
      int exam,
      Span<const int> available_slots
  ) const -> double {
    const Span<const double> proximity_row = worker.proximity_delta.row(exam);
    double min_delta = INFINITY;
    double max_delta = -min_delta;
    for (int slot : available_slots) {
      const double delta = proximity_row[slot] + worker.state.delta_high_load_penalty(exam, slot);
      assert(
          std::abs(delta - worker.state.delta_penalty(exam, slot))
          <= SearchRun::improvement_tolerance(delta)
      );
      worker.slot_delta_penalties[slot] = delta;
      min_delta = std::min(min_delta, delta);
      max_delta = std::max(max_delta, delta);
    }

    const double alpha = params_.alpha();
    const double beta = params_.beta();
    const double smoothing = params_.heuristic_smoothing();
    const double delta_span = max_delta - min_delta;
    const double inverse_delta_span = delta_span > 0.0 ? 1.0 / delta_span : 0.0;

    auto max_log_weight = -double(INFINITY);
    bool has_nan_weight = false;
    for (int slot : available_slots) {
      const double normalized_delta =
          delta_span > 0.0 ? (worker.slot_delta_penalties[slot] - min_delta) * inverse_delta_span
                           : 0.0;

      double log_weight = 0.0;
      if (alpha > 0.0) {
        log_weight += alpha * std::log(pheromone_[exam, slot]);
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

    const auto fallback_uniform = [&]() -> double {
      for (int slot : available_slots) {
        worker.slot_weights[slot] = 1.0;
      }
      return double(available_slots.size());
    };

    if (has_nan_weight || !std::isfinite(max_log_weight)) {
      return fallback_uniform();
    }

    double total_weight = 0.0;
    for (int slot : available_slots) {
      worker.slot_weights[slot] = std::exp(worker.slot_weights[slot] - max_log_weight);
      total_weight += worker.slot_weights[slot];
    }
    if (!std::isfinite(total_weight) || total_weight <= 0.0) {
      return fallback_uniform();
    }
    return total_weight;
  }

  [[nodiscard]] auto construct_ant(AntWorker& worker) const -> bool {
    worker.state.reset();
    worker.proximity_delta.fill(0.0);
    for (int step = 0; step < problem_.num_exams; ++step) {
      const int exam = select_next_exam(worker.state);
      worker.state.collect_feasible_slots(exam, worker.feasible_slots);
      if (worker.feasible_slots.empty()) {
        return false;
      }
      const double total_weight = score_available_slots(worker, exam, worker.feasible_slots);
      const int slot = worker.sample_slot(worker.feasible_slots, total_weight);
      worker.state.assign(exam, slot, worker.slot_delta_penalties[slot]);
      update_proximity_delta(worker, exam, slot);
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
      if (run.clock().is_expired()) {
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

  void update_pheromone(const Vector<int>& schedule) {
    const double retention = 1.0 - params_.rho();
    for (int exam : problem_.exams()) {
      const int assigned_slot = schedule[exam];
      for (int slot : problem_.feasible_slots_by_exam[exam]) {
        const double target = slot == assigned_slot ? params_.tau_max() : params_.tau_min();
        const double deposit = params_.rho() * target;
        pheromone_[exam, slot] = (retention * pheromone_[exam, slot]) + deposit;
      }
    }
  }

  [[nodiscard]] auto run_one_iteration(SearchRun& run) -> IterationOutcome {
    const int workers = std::min(params_.num_workers(), params_.num_ants());
    std::atomic<bool> budget_expired{false};

#pragma omp parallel for schedule(dynamic) if (workers > 1) num_threads(workers)
    for (int ant = 0; ant < params_.num_ants(); ++ant) {
      run_ant_retries(workers_[ant], run, budget_expired);
    }

    AntWorker* best_worker = find_best_worker();
    bool expired = budget_expired.load(std::memory_order_relaxed);
    if (best_worker == nullptr) {
      return {.improved = false, .budget_expired = expired};
    }

    if (*intensifier_ && !expired) {
      const std::optional<double> remaining = run.clock().remaining_seconds();
      if (remaining.has_value() && *remaining <= 0.0) {
        expired = true;
      } else {
        const IterationBestContext context{
            .seed = next_intensifier_seed(),
            .remaining_budget = SearchBudget(remaining),
        };
        if ((*intensifier_)(best_worker->state, context) || run.clock().is_expired()) {
          expired = true;
        }
      }
    }

    const bool improved = run.record_candidate(best_worker->state);
    if (!expired) {
      update_pheromone(best_worker->state.assigned_slots());
    }
    return {.improved = improved, .budget_expired = expired};
  }
};

}  // namespace

auto solve(
    const ProblemData& problem,
    Params params,
    evaluation::Params evaluation_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback,
    const IterationBestIntensifier& intensifier
) -> SlotResult {
  params.validate_stopping(budget, bool(callback));
  const evaluation::SlotEvaluator evaluator(problem, evaluation_params);
  SearchRun run(budget, callback);
  return AntColony(evaluator, params, base_seed, intensifier).run(run);
}

}  // namespace cetp::slots::aco
