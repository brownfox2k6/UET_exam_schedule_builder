#include "slots/trajectory/tabu_search/tabu_search.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/trajectory_runner.hpp"
#include "slots/trajectory/tabu_search/params.hpp"
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::tabu_search {
namespace {

constexpr int CALLBACK_POLL_MASK = 63;
constexpr int MAX_SAMPLE_ATTEMPT_MULTIPLIER = 4;

struct TabuAssignment {
  ExamId exam = INVALID_EXAM;
  SlotId slot = UNASSIGNED_SLOT;
};

[[nodiscard]] auto saturating_multiply(int value, int multiplier) noexcept -> int {
  const int limit = INT_MAX / multiplier;
  return value > limit ? INT_MAX : value * multiplier;
}

class CandidateChoice {
public:
  explicit CandidateChoice(int max_transitions) { transitions_.reserve(max_transitions); }

  [[nodiscard]] auto has_move() const noexcept -> bool { return !transitions_.empty(); }
  [[nodiscard]] auto delta() const noexcept -> double { return delta_; }
  [[nodiscard]] auto move() const noexcept -> NeighborhoodMove {
    return {.transitions = transitions_, .delta = delta_};
  }

  void reset() noexcept {
    transitions_.clear();
    delta_ = 0.0;
    tie_count_ = 0;
  }

  void record_winner(const NeighborhoodMove& candidate) {
    assign(candidate);
    tie_count_ = 1;
  }

  void consider_tie(const NeighborhoodMove& candidate, std::mt19937& random_engine) {
    ++tie_count_;
    if (random_int(random_engine, 0, tie_count_) == 0) {
      assign(candidate);
    }
  }

private:
  void assign(const NeighborhoodMove& candidate) {
    delta_ = candidate.delta;
    transitions_.assign_range(candidate.transitions);
  }

  Vector<ExamTransition> transitions_;
  double delta_ = 0.0;
  int tie_count_ = 0;
};

class SelectionState {
public:
  explicit SelectionState(int max_transitions)
      : best_(max_transitions),
        fallback_(max_transitions) {}

  void reset() noexcept {
    best_.reset();
    fallback_.reset();
    fallback_expiry_ = INT64_MAX;
  }

  [[nodiscard]] auto has_admissible() const noexcept -> bool { return best_.has_move(); }

  void consider_admissible(
      double current_penalty,
      const NeighborhoodMove& candidate,
      std::mt19937& random_engine
  ) {
    const double tolerance = SearchRun::improvement_tolerance(current_penalty);
    if (!best_.has_move() || candidate.delta < (best_.delta() - tolerance)) {
      best_.record_winner(candidate);
      return;
    }
    if (std::abs(candidate.delta - best_.delta()) <= tolerance) {
      best_.consider_tie(candidate, random_engine);
    }
  }

  void consider_fallback(
      double current_penalty,
      const NeighborhoodMove& candidate,
      int64_t expiry,
      std::mt19937& random_engine
  ) {
    const double tolerance = SearchRun::improvement_tolerance(current_penalty);
    const bool strictly_better =
        !fallback_.has_move() || expiry < fallback_expiry_
        || (expiry == fallback_expiry_ && candidate.delta < (fallback_.delta() - tolerance));
    if (strictly_better) {
      fallback_.record_winner(candidate);
      fallback_expiry_ = expiry;
      return;
    }
    if (expiry == fallback_expiry_ && std::abs(candidate.delta - fallback_.delta()) <= tolerance) {
      fallback_.consider_tie(candidate, random_engine);
    }
  }

  [[nodiscard]] auto chosen() const noexcept -> const CandidateChoice* {
    if (best_.has_move()) {
      return &best_;
    }
    if (fallback_.has_move()) {
      return &fallback_;
    }
    return nullptr;
  }

private:
  CandidateChoice best_;
  CandidateChoice fallback_;
  int64_t fallback_expiry_ = INT64_MAX;
};

class TabuSolver {
public:
  TabuSolver(
      SlotState& state,
      NeighborhoodSampler& sampler,
      const Params& params,
      std::mt19937& random_engine,
      SearchRun& run
  )
      : state_(state),
        sampler_(sampler),
        params_(params),
        random_engine_(random_engine),
        run_(run),
        tabu_until_(state.problem().num_exams, state.problem().num_slots, 0),
        selection_(state.problem().num_exams) {}

  void run() {
    const int64_t max_iterations = resolve_optional_limit(params_.num_iterations());
    for (int64_t iteration = 1; iteration <= max_iterations; ++iteration) {
      if (run_.check_budget()) {
        break;
      }

      select_best_candidate(iteration);
      if (run_.stopped_early()) {
        break;
      }

      const bool improved = commit_selection(iteration);
      if (!run_.step_iteration(improved)) {
        break;
      }
    }
  }

private:
  [[nodiscard]] auto move_tabu_expiry(const NeighborhoodMove& move) const -> int64_t {
    int64_t max_expiry = 0;
    for (const ExamTransition& transition : move.transitions) {
      max_expiry = std::max(max_expiry, tabu_until_[transition.exam, transition.new_slot]);
    }
    return max_expiry;
  }

  [[nodiscard]] auto meets_aspiration(const NeighborhoodMove& move, double best_penalty) const
      -> bool {
    return (state_.penalty() + move.delta)
           < (best_penalty - SearchRun::improvement_tolerance(best_penalty));
  }

  void evaluate_candidate(
      const NeighborhoodMove& candidate,
      int64_t iteration,
      double best_penalty
  ) {
    const int64_t expiry = move_tabu_expiry(candidate);
    if (expiry < iteration || meets_aspiration(candidate, best_penalty)) {
      selection_.consider_admissible(state_.penalty(), candidate, random_engine_);
      return;
    }
    if (!selection_.has_admissible()) {
      selection_.consider_fallback(state_.penalty(), candidate, expiry, random_engine_);
    }
  }

  void select_best_candidate(int64_t iteration) {
    selection_.reset();
    const double best_penalty = run_.best_penalty();
    const int target_candidates = params_.candidate_list_size();
    const int max_attempts = saturating_multiply(target_candidates, MAX_SAMPLE_ATTEMPT_MULTIPLIER);
    int feasible_found = 0;
    for (int attempt = 0; attempt < max_attempts && feasible_found < target_candidates; ++attempt) {
      if (run_.check_budget()) {
        return;
      }
      const std::optional<NeighborhoodMove> candidate =
          sampler_.sample(state_, params_.move_probabilities(), random_engine_);
      if (candidate.has_value()) {
        ++feasible_found;
        evaluate_candidate(*candidate, iteration, best_penalty);
      }
    }
  }

  void mark_tabu(TabuAssignment assignment, int64_t expiry) {
    tabu_until_[assignment.exam, assignment.slot] =
        std::max(tabu_until_[assignment.exam, assignment.slot], expiry);
  }

  void apply_chosen_move(const NeighborhoodMove& move, int64_t tabu_expiry) {
    for (const ExamTransition& transition : move.transitions) {
      mark_tabu({.exam = transition.exam, .slot = transition.old_slot}, tabu_expiry);
    }
    state_.apply_reassignments(move.transitions, move.delta);
  }

  [[nodiscard]] auto commit_selection(int64_t iteration) -> bool {
    const CandidateChoice* chosen = selection_.chosen();
    if (chosen == nullptr) {
      return false;
    }
    const int tenure =
        random_int_inclusive(random_engine_, params_.min_tenure(), params_.max_tenure());
    apply_chosen_move(chosen->move(), iteration + int64_t(tenure));
    return run_.record_candidate(state_);
  }

  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  SlotState& state_;
  NeighborhoodSampler& sampler_;
  const Params& params_;
  std::mt19937& random_engine_;
  SearchRun& run_;
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

  Matrix<int64_t> tabu_until_;
  SelectionState selection_;
};

}  // namespace

auto improve(
    const ProblemData& problem,
    const Schedule& schedule,
    Params params,
    evaluation::Params evaluation_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  params.validate_stopping(budget, bool(callback));
  return run_trajectory_search(
      problem,
      schedule,
      evaluation_params,
      budget,
      base_seed,
      callback,
      {.clock_check_mask = 0, .callback_poll_mask = CALLBACK_POLL_MASK},
      [&params](
          SlotState& state,
          NeighborhoodSampler& sampler,
          std::mt19937& random_engine,
          SearchRun& run
      ) -> void { TabuSolver(state, sampler, params, random_engine, run).run(); }
  );
}

auto improve_in_place(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    SearchBudget budget,
    uint64_t base_seed
) -> bool {
  params.validate_stopping(budget, false);
  return run_trajectory_search_in_place(
      state,
      sampler,
      budget,
      base_seed,
      {.clock_check_mask = 0, .callback_poll_mask = CALLBACK_POLL_MASK},
      [&params](
          SlotState& current_state,
          NeighborhoodSampler& current_sampler,
          std::mt19937& random_engine,
          SearchRun& run
      ) -> void { TabuSolver(current_state, current_sampler, params, random_engine, run).run(); }
  );
}

}  // namespace cetp::slots::tabu_search
