#include "slots/trajectory/tabu_search/tabu_search.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <optional>
#include <random>

#include "domain/types.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/reservoir_selector.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/tolerance.hpp"
#include "slots/trajectory/tabu_search/params.hpp"
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::tabu_search {
namespace {

constexpr int MAX_SAMPLE_ATTEMPT_MULTIPLIER = 4;

struct TabuAssignment {
  ExamId exam = INVALID_EXAM;
  SlotId slot = UNASSIGNED_SLOT;
};

[[nodiscard]] auto saturating_multiply(int value, int multiplier) noexcept -> int {
  const int limit = INT_MAX / multiplier;
  return value > limit ? INT_MAX : value * multiplier;
}

class StoredCandidate {
public:
  explicit StoredCandidate(int max_transitions) { transitions_.reserve(max_transitions); }

  void reset() noexcept {
    transitions_.clear();
    delta_ = 0.0;
    selector_.reset();
  }

  [[nodiscard]] auto has_value() const noexcept -> bool { return selector_.has_value(); }
  [[nodiscard]] auto move() const noexcept -> NeighborhoodMove {
    return {.transitions = transitions_, .delta = delta_};
  }

  void replace(const NeighborhoodMove& candidate) {
    selector_.reset_to(candidate.delta);
    assign(candidate);
  }

  void consider(const NeighborhoodMove& candidate, double tolerance, std::mt19937& random_engine) {
    if (selector_.consider(candidate.delta, tolerance, random_engine)) {
      assign(candidate);
    }
  }

private:
  void assign(const NeighborhoodMove& candidate) {
    delta_ = candidate.delta;
    transitions_.assign_range(candidate.transitions);
  }

  ReservoirMinSelector selector_;
  Vector<ExamTransition> transitions_;
  double delta_ = 0.0;
};

class FallbackCandidate {
public:
  explicit FallbackCandidate(int max_transitions)
      : candidate_(max_transitions) {}

  void reset() noexcept {
    candidate_.reset();
    expiry_ = INT64_MAX;
  }

  [[nodiscard]] auto has_value() const noexcept -> bool { return candidate_.has_value(); }
  [[nodiscard]] auto move() const noexcept -> NeighborhoodMove { return candidate_.move(); }

  void consider(
      const NeighborhoodMove& candidate,
      int64_t expiry,
      double tolerance,
      std::mt19937& random_engine
  ) {
    if (!candidate_.has_value() || expiry < expiry_) {
      expiry_ = expiry;
      candidate_.replace(candidate);
      return;
    }
    if (expiry == expiry_) {
      candidate_.consider(candidate, tolerance, random_engine);
    }
  }

private:
  StoredCandidate candidate_;
  int64_t expiry_ = INT64_MAX;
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
        best_admissible_(state.problem().num_exams),
        best_fallback_(state.problem().num_exams) {}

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
    return (state_.penalty() + move.delta) < (best_penalty - improvement_tolerance(best_penalty));
  }

  void evaluate_candidate(
      const NeighborhoodMove& candidate,
      int64_t iteration,
      double best_penalty
  ) {
    const int64_t expiry = move_tabu_expiry(candidate);
    const double tolerance = improvement_tolerance(state_.penalty());
    if (expiry < iteration || meets_aspiration(candidate, best_penalty)) {
      best_admissible_.consider(candidate, tolerance, random_engine_);
      return;
    }
    if (best_admissible_.has_value()) {
      return;
    }
    best_fallback_.consider(candidate, expiry, tolerance, random_engine_);
  }

  void select_best_candidate(int64_t iteration) {
    best_admissible_.reset();
    best_fallback_.reset();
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
    state_.apply(move);
  }

  [[nodiscard]] auto commit_selection(int64_t iteration) -> bool {
    std::optional<NeighborhoodMove> chosen;
    if (best_admissible_.has_value()) {
      chosen = std::optional(best_admissible_.move());
    } else if (best_fallback_.has_value()) {
      chosen = std::optional(best_fallback_.move());
    } else {
      return false;
    }
    const int tenure =
        random_int_inclusive(random_engine_, params_.min_tenure(), params_.max_tenure());
    apply_chosen_move(*chosen, iteration + int64_t(tenure));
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
  StoredCandidate best_admissible_;
  FallbackCandidate best_fallback_;
};

}  // namespace

void run(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& search_run
) {
  TabuSolver(state, sampler, params, random_engine, search_run).run();
}

}  // namespace cetp::slots::tabu_search
