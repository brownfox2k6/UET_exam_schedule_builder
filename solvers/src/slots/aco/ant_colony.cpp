#include "slots/aco/ant_colony.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>

#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "problem_data.hpp"
#include "slots/aco/params.hpp"
#include "slots/construction.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::aco {
namespace {

// Per-ant mutable state and reusable scratch buffers so OpenMP threads never share or reallocate
// per-slot arrays across iterations.
class AntWorker {
public:
  // NOLINTBEGIN(*-non-private-*)
  SlotState state;
  Vector<double> slot_weights;
  Vector<double> slot_delta_penalties;
  Vector<int> feasible_slots;
  bool feasible = false;
  // NOLINTEND(*-non-private-*)

  AntWorker(const evaluation::SlotEvaluator& evaluator, uint64_t base_seed, int ant)
      : state(evaluator),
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
  AntColony(const evaluation::SlotEvaluator& evaluator, const Params& params, uint64_t base_seed)
      : problem_(evaluator.problem()),
        params_(params),
        pheromone_(problem_.num_exams, problem_.num_slots, params_.tau_max()) {
    const int num_ants = params_.num_ants();
    workers_.reserve(num_ants);
    for (int ant = 0; ant < num_ants; ++ant) {
      workers_.emplace_back(evaluator, base_seed, ant);
    }
  }

  [[nodiscard]] auto run(SearchRun& run) -> SlotResult {
    const std::optional<int> num_iters = params_.num_iters();
    for (int64_t iteration = 0; !num_iters.has_value() || iteration < *num_iters; ++iteration) {
      if (run.check_budget()) {
        break;
      }
      const IterationOutcome outcome = run_one_iteration(run);
      if (outcome.budget_expired) {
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
    // NOLINTBEGIN(*-non-private-*)
    bool improved = false;
    bool budget_expired = false;
    // NOLINTEND(*-non-private-*)
  };
  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  const ProblemData& problem_;
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)
  Params params_;
  Matrix<double> pheromone_;
  Vector<AntWorker> workers_;

  // Scores each available slot in log-space (`alpha * log(tau) + beta * log(eta)`) and applies the
  // log-sum-exp shift before `exp()` to preserve exact probabilities without overflow or underflow.
  [[nodiscard]] auto score_available_slots(
      AntWorker& worker,
      int exam,
      Span<const int> available_slots
  ) const -> double {
    auto max_log_weight = double(-INFINITY);
    for (int slot : available_slots) {
      const double delta = worker.state.delta_penalty(exam, slot);
      worker.slot_delta_penalties[slot] = delta;

      const double eta = 1.0 / (1.0 + delta);     // heuristic
      const double tau = pheromone_[exam, slot];  // pheromone
      const double log_weight =
          (params_.alpha() * std::log(tau)) + (params_.beta() * std::log(eta));
      worker.slot_weights[slot] = log_weight;
      max_log_weight = std::max(max_log_weight, log_weight);
    }

    double total_weight = 0.0;
    for (int slot : available_slots) {
      worker.slot_weights[slot] = std::exp(worker.slot_weights[slot] - max_log_weight);
      total_weight += worker.slot_weights[slot];
    }
    return total_weight;
  }

  [[nodiscard]] auto construct_ant(AntWorker& worker) const -> bool {
    worker.state.reset();
    for (int step = 0; step < problem_.num_exams; ++step) {
      const int exam = select_next_exam(worker.state);
      worker.state.collect_feasible_slots(exam, worker.feasible_slots);
      if (worker.feasible_slots.empty()) {
        return false;
      }
      const double total_weight = score_available_slots(worker, exam, worker.feasible_slots);
      const int slot = worker.sample_slot(worker.feasible_slots, total_weight);
      worker.state.assign(exam, slot, worker.slot_delta_penalties[slot]);
    }
    return true;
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
      workers_[ant].feasible = false;
      if (budget_expired.load(std::memory_order_relaxed)) {
        continue;
      }
      bool is_feasible = false;
      for (int retry = 0; !is_feasible && retry < params_.max_retries(); ++retry) {
        if (run.clock().is_expired()) {
          budget_expired.store(true, std::memory_order_relaxed);
          break;
        }
        is_feasible = construct_ant(workers_[ant]);
      }
      workers_[ant].feasible = is_feasible;
    }

    AntWorker* best_worker = nullptr;
    for (AntWorker& worker : workers_) {
      if (!worker.feasible) {
        continue;
      }
      if (best_worker == nullptr || worker.state.penalty() < best_worker->state.penalty()) {
        best_worker = &worker;
      }
    }
    const bool expired = budget_expired.load(std::memory_order_relaxed);
    if (best_worker == nullptr) {
      return {.improved = false, .budget_expired = expired};
    }

    const bool improved = run.record_candidate(best_worker->state);
    update_pheromone(best_worker->state.assigned_slots());
    return {.improved = improved, .budget_expired = expired};
  }
};

}  // namespace

auto solve(
    const ProblemData& problem,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  if (!params.num_iters().has_value() && !budget.time_limit().has_value() && !callback) {
    throw std::invalid_argument(
        "ACO.num_iters=None requires SearchBudget.time_limit or a cancellation callback"
    );
  }
  const evaluation::SlotEvaluator evaluator(problem, eval_params);
  SearchRun run(evaluator, budget, callback);
  return AntColony(evaluator, params, base_seed).run(run);
}

}  // namespace cetp::slots::aco
