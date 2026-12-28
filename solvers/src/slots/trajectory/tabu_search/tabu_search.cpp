#include "slots/trajectory/tabu_search/tabu_search.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <random>

#include "slots/core/reservoir_selector.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/tolerance.hpp"
#include "slots/trajectory/common/neighborhood.hpp"
#include "slots/trajectory/tabu_search/params.hpp"
#include "utils/limits.hpp"
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::tabu_search {
namespace {

constexpr int MAX_SAMPLE_ATTEMPT_MULTIPLIER = 4;
constexpr int CANDIDATE_BUDGET_CHECK_MASK = 63;

[[nodiscard]] constexpr auto saturating_multiply(int value, int multiplier) noexcept -> int {
  const int limit = I32_MAX / multiplier;
  return value > limit ? I32_MAX : value * multiplier;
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
    assert(has_value());
    return {.transitions = transitions_, .delta = delta_};
  }

  void replace(const NeighborhoodMove& move_proposal) {
    selector_.reset_to(move_proposal.delta);
    assign(move_proposal);
  }

  void consider(
      const NeighborhoodMove& move_proposal,
      double tolerance,
      std::mt19937& random_engine
  ) {
    if (selector_.consider(move_proposal.delta, tolerance, random_engine)) {
      assign(move_proposal);
    }
  }

private:
  void assign(const NeighborhoodMove& move_proposal) {
    delta_ = move_proposal.delta;
    transitions_.assign_range(move_proposal.transitions);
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
    expiry_ = I64_MAX;
  }

  [[nodiscard]] auto has_value() const noexcept -> bool { return candidate_.has_value(); }
  [[nodiscard]] auto move() const noexcept -> NeighborhoodMove { return candidate_.move(); }

  void consider(
      const NeighborhoodMove& move_proposal,
      int64_t expiry,
      double tolerance,
      std::mt19937& random_engine
  ) {
    if (!candidate_.has_value() || expiry < expiry_) {
      expiry_ = expiry;
      candidate_.replace(move_proposal);
      return;
    }
    if (expiry == expiry_) {
      candidate_.consider(move_proposal, tolerance, random_engine);
    }
  }

private:
  StoredCandidate candidate_;
  int64_t expiry_ = I64_MAX;
};

class TabuSolver {
public:
  TabuSolver(
      SlotState& state,
      NeighborhoodSampler& sampler,
      const Params& params,
      std::mt19937& random_engine,
      SearchRun& search_run
  )
      : state_(&state),
        sampler_(&sampler),
        params_(&params),
        random_engine_(&random_engine),
        search_run_(&search_run),
        tabu_until_(state.problem().exams.count(), state.problem().slots.count(), 0),
        best_admissible_(state.problem().exams.count()),
        best_fallback_(state.problem().exams.count()) {}

  void run() {
    const int64_t max_iterations = resolve_optional_limit(params_->num_iterations());
    for (int64_t iteration = 1; iteration <= max_iterations; ++iteration) {
      if (search_run_->is_budget_expired()) {
        break;
      }
      select_best_candidate(iteration);
      if (search_run_->is_stopped_early()) {
        break;
      }
      const bool improved = commit_selection(iteration);
      if (!search_run_->step_iteration(improved)) {
        break;
      }
    }
  }

private:
  [[nodiscard]] auto move_tabu_expiry(const NeighborhoodMove& move) const noexcept -> int64_t {
    int64_t max_expiry = 0;
    for (const ExamTransition& transition : move.transitions) {
      max_expiry = std::max(max_expiry, tabu_until_[transition.exam, transition.new_slot]);
    }
    return max_expiry;
  }

  [[nodiscard]] auto meets_aspiration(
      const NeighborhoodMove& move,
      double incumbent_penalty
  ) const noexcept -> bool {
    return (state_->penalty() + move.delta)
           < (incumbent_penalty - penalty_tolerance(incumbent_penalty));
  }

  void evaluate_move(const NeighborhoodMove& move, int64_t iteration, double incumbent_penalty) {
    const int64_t expiry = move_tabu_expiry(move);
    const double tolerance = penalty_tolerance(state_->penalty());
    if (expiry < iteration || meets_aspiration(move, incumbent_penalty)) {
      best_admissible_.consider(move, tolerance, *random_engine_);
      return;
    }
    if (best_admissible_.has_value()) {
      return;
    }
    best_fallback_.consider(move, expiry, tolerance, *random_engine_);
  }

  void select_best_candidate(int64_t iteration) {
    best_admissible_.reset();
    best_fallback_.reset();
    const double incumbent_penalty = search_run_->incumbent_penalty();
    const int target_candidates = params_->candidate_list_size();
    const int max_attempts = saturating_multiply(target_candidates, MAX_SAMPLE_ATTEMPT_MULTIPLIER);
    int candidates_found = 0;
    for (int attempt = 0; attempt < max_attempts && candidates_found < target_candidates;
         ++attempt) {
      if (attempt > 0 && (attempt & CANDIDATE_BUDGET_CHECK_MASK) == 0
          && search_run_->is_budget_expired(true)) {
        return;
      }
      const std::optional<NeighborhoodMove> move =
          sampler_->sample(*state_, params_->move_weights(), *random_engine_);
      if (move.has_value()) {
        ++candidates_found;
        evaluate_move(*move, iteration, incumbent_penalty);
      }
    }
  }

  [[nodiscard]] auto commit_selection(int64_t iteration) -> bool {
    if (!best_admissible_.has_value() && !best_fallback_.has_value()) {
      return false;
    }
    const NeighborhoodMove chosen =
        best_admissible_.has_value() ? best_admissible_.move() : best_fallback_.move();
    const int tenure =
        random_int_inclusive(*random_engine_, params_->min_tenure(), params_->max_tenure());
    const int64_t tabu_expiry = iteration + int64_t(tenure);
    for (const ExamTransition& transition : chosen.transitions) {
      int64_t& slot_expiry = tabu_until_[transition.exam, transition.old_slot];
      slot_expiry = std::max(slot_expiry, tabu_expiry);
    }
    state_->apply(chosen);
    return search_run_->try_update_incumbent(*state_);
  }

  SlotState* state_ = nullptr;
  NeighborhoodSampler* sampler_ = nullptr;
  const Params* params_ = nullptr;
  std::mt19937* random_engine_ = nullptr;
  SearchRun* search_run_ = nullptr;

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
