#include "slots/tabu_search/tabu_search.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/neighborhood.hpp"
#include "slots/search_budget.hpp"
#include "slots/search_run.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "slots/tabu_search/params.hpp"
#include "slots/trajectory_runner.hpp"
#include "utils/matrix.hpp"
#include "utils/random.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::tabu_search {
namespace {

constexpr int CALLBACK_POLL_MASK = 63;
constexpr int MAX_SAMPLE_ATTEMPT_MULTIPLIER = 4;
constexpr int DIVERSIFICATION_PERTURB_MOVES = 3;
constexpr int DIVERSIFICATION_MAX_ATTEMPTS = 24;

[[nodiscard]] auto saturating_multiply(int value, int multiplier) noexcept -> int {
  const int limit = INT_MAX / multiplier;
  return value > limit ? INT_MAX : value * multiplier;
}

class CandidateChoice {
public:
  [[nodiscard]] auto has_move() const noexcept -> bool { return move_.has_value(); }
  [[nodiscard]] auto move() const noexcept -> const NeighborhoodMove& { return *move_; }
  [[nodiscard]] auto kempe_chain() const noexcept -> const SlotState::KempeChain& {
    return kempe_chain_;
  }

  void reset() noexcept {
    move_.reset();
    tie_count_ = 0;
  }

  void record_winner(const SlotState& state, const NeighborhoodMove& candidate) {
    assign(state, candidate);
    tie_count_ = 1;
  }

  void consider_tie(
      const SlotState& state,
      const NeighborhoodMove& candidate,
      std::mt19937& random_engine
  ) {
    ++tie_count_;
    if (random_int(random_engine, 0, tie_count_) == 0) {
      assign(state, candidate);
    }
  }

private:
  void assign(const SlotState& state, const NeighborhoodMove& candidate) {
    move_ = candidate;
    if (candidate.kind == MoveKind::KEMPE_CHAIN) {
      state.copy_prepared_kempe_chain(kempe_chain_);
    }
  }

  std::optional<NeighborhoodMove> move_;
  SlotState::KempeChain kempe_chain_;
  int tie_count_ = 0;
};

class SelectionState {
public:
  void reset() noexcept {
    best_.reset();
    fallback_.reset();
    fallback_expiry_ = INT64_MAX;
  }

  [[nodiscard]] auto has_admissible() const noexcept -> bool { return best_.has_move(); }

  void consider_admissible(
      const SlotState& state,
      const NeighborhoodMove& candidate,
      std::mt19937& random_engine
  ) {
    const double tolerance = SearchRun::improvement_tolerance(state.penalty());
    if (!best_.has_move() || candidate.delta < (best_.move().delta - tolerance)) {
      best_.record_winner(state, candidate);
      return;
    }
    if (std::abs(candidate.delta - best_.move().delta) <= tolerance) {
      best_.consider_tie(state, candidate, random_engine);
    }
  }

  void consider_fallback(
      const SlotState& state,
      const NeighborhoodMove& candidate,
      int64_t expiry,
      std::mt19937& random_engine
  ) {
    const double tolerance = SearchRun::improvement_tolerance(state.penalty());
    const bool strictly_better =
        !fallback_.has_move() || expiry < fallback_expiry_
        || (expiry == fallback_expiry_ && candidate.delta < (fallback_.move().delta - tolerance));
    if (strictly_better) {
      fallback_.record_winner(state, candidate);
      fallback_expiry_ = expiry;
      return;
    }
    if (expiry == fallback_expiry_
        && std::abs(candidate.delta - fallback_.move().delta) <= tolerance) {
      fallback_.consider_tie(state, candidate, random_engine);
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
  TabuSolver(SlotState& state, const Params& params, std::mt19937& random_engine, SearchRun& run)
      : state_(state),
        params_(params),
        random_engine_(random_engine),
        run_(run),
        tabu_until_(state.problem().num_exams, state.problem().num_slots, 0),
        stagnation_(params.diversification_patience()) {
    if (params_.candidate_list_size() == 0) {
      state_.enable_delta_table();
    }
  }

  void run() {
    const int64_t max_iterations = resolve_optional_limit(params_.num_iters());
    for (int64_t iteration = 1; iteration <= max_iterations; ++iteration) {
      if (run_.check_budget()) {
        break;
      }

      select_best_candidate(iteration);
      if (run_.stopped_early()) {
        break;
      }

      bool improved = commit_selection(iteration);
      improved = diversify_if_stagnated(improved);
      if (!run_.step_iteration(improved)) {
        break;
      }
    }
  }

private:
  [[nodiscard]] auto move_tabu_expiry(const NeighborhoodMove& move) const -> int64_t {
    switch (move.kind) {
    case MoveKind::SINGLE_MOVE:
      return tabu_until_[move.exam_1, move.target_slot];
    case MoveKind::KEMPE_CHAIN: {
      const Span<const int> exams = state_.prepared_kempe_exams();
      const Span<const int> destination_slots = state_.prepared_kempe_destination_slots();
      int64_t max_expiry = 0;
      for (int index = 0; index < exams.size(); ++index) {
        max_expiry = std::max(max_expiry, tabu_until_[exams[index], destination_slots[index]]);
      }
      return max_expiry;
    }
    case MoveKind::SWAP: {
      const int slot_1 = state_.assigned_slot(move.exam_1);
      const int slot_2 = state_.assigned_slot(move.exam_2);
      return std::max(tabu_until_[move.exam_1, slot_2], tabu_until_[move.exam_2, slot_1]);
    }
    }
    return 0;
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
      selection_.consider_admissible(state_, candidate, random_engine_);
      return;
    }
    if (!selection_.has_admissible()) {
      selection_.consider_fallback(state_, candidate, expiry, random_engine_);
    }
  }

  void select_exhaustive_1_move(int64_t iteration, double best_penalty) {
    for (int exam : state_.problem().exams()) {
      if (run_.check_budget()) {
        return;
      }
      const int current_slot = state_.assigned_slot(exam);
      for (int new_slot : state_.conflict_free_slots(exam)) {
        if (new_slot != current_slot && state_.can_fit_capacity(exam, new_slot)) {
          const NeighborhoodMove candidate{
              .kind = MoveKind::SINGLE_MOVE,
              .exam_1 = exam,
              .target_slot = new_slot,
              .delta = state_.delta_penalty(exam, new_slot),
          };
          evaluate_candidate(candidate, iteration, best_penalty);
        }
      }
    }
  }

  void select_sampled_move(int64_t iteration, double best_penalty) {
    const int target_candidates = params_.candidate_list_size();
    const int max_attempts = saturating_multiply(target_candidates, MAX_SAMPLE_ATTEMPT_MULTIPLIER);
    int feasible_found = 0;
    for (int attempt = 0; attempt < max_attempts && feasible_found < target_candidates; ++attempt) {
      if (run_.check_budget()) {
        return;
      }
      const std::optional<NeighborhoodMove> candidate =
          sample_neighborhood_move(state_, params_.move_probabilities(), random_engine_);
      if (candidate.has_value()) {
        ++feasible_found;
        evaluate_candidate(*candidate, iteration, best_penalty);
      }
    }
  }

  void select_best_candidate(int64_t iteration) {
    selection_.reset();
    const double best_penalty = run_.best_penalty();
    if (params_.candidate_list_size() == 0) {
      select_exhaustive_1_move(iteration, best_penalty);
      return;
    }
    select_sampled_move(iteration, best_penalty);
  }

  void mark_tabu(int exam, int slot, int64_t expiry) {
    tabu_until_[exam, slot] = std::max(tabu_until_[exam, slot], expiry);
  }

  void apply_chosen_move(
      const NeighborhoodMove& move,
      const SlotState::KempeChain& kempe_chain,
      int64_t tabu_expiry
  ) {
    switch (move.kind) {
    case MoveKind::SINGLE_MOVE: {
      const int old_slot = state_.assigned_slot(move.exam_1);
      state_.apply_move(move.exam_1, move.target_slot, move.delta);
      mark_tabu(move.exam_1, old_slot, tabu_expiry);
      return;
    }
    case MoveKind::SWAP: {
      const int slot_1 = state_.assigned_slot(move.exam_1);
      const int slot_2 = state_.assigned_slot(move.exam_2);
      state_.apply_swap(move.exam_1, move.exam_2, move.delta);
      mark_tabu(move.exam_1, slot_1, tabu_expiry);
      mark_tabu(move.exam_2, slot_2, tabu_expiry);
      return;
    }
    case MoveKind::KEMPE_CHAIN: {
      for (int exam : kempe_chain.exams) {
        mark_tabu(exam, state_.assigned_slot(exam), tabu_expiry);
      }
      state_.apply_kempe_chain(kempe_chain, move.delta);
      return;
    }
    }
  }

  [[nodiscard]] auto commit_selection(int64_t iteration) -> bool {
    const CandidateChoice* chosen = selection_.chosen();
    if (chosen == nullptr) {
      return false;
    }
    const int tenure =
        random_int_inclusive(random_engine_, params_.min_tenure(), params_.max_tenure());
    apply_chosen_move(chosen->move(), chosen->kempe_chain(), iteration + int64_t(tenure));
    return run_.record_candidate(state_);
  }

  [[nodiscard]] auto diversify_if_stagnated(bool improved) -> bool {
    if (!stagnation_.record(improved)) {
      return improved;
    }
    // Clear tabu memory without re-tabuing perturbation moves so post-restart search can explore
    // freely around the perturbed basin.
    tabu_until_.fill(0);
    restart_from_incumbent(
        state_,
        run_,
        params_.move_probabilities(),
        {
            .target_moves = DIVERSIFICATION_PERTURB_MOVES,
            .max_attempts = DIVERSIFICATION_MAX_ATTEMPTS,
        },
        random_engine_
    );
    return run_.record_candidate(state_);
  }

  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  SlotState& state_;
  const Params& params_;
  std::mt19937& random_engine_;
  SearchRun& run_;
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

  Matrix<int64_t> tabu_until_;
  StagnationCounter stagnation_;
  SelectionState selection_;
};

}  // namespace

auto improve(
    const ProblemData& problem,
    const Vector<int>& schedule,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget,
    uint64_t base_seed,
    const SlotProgressCallback& callback
) -> SlotResult {
  validate_stopping_condition(
      params.num_iters().has_value(),
      budget,
      bool(callback),
      "Tabu.num_iters"
  );
  return run_trajectory_search(
      problem,
      schedule,
      eval_params,
      budget,
      base_seed,
      callback,
      {.clock_check_mask = 0, .callback_poll_mask = CALLBACK_POLL_MASK},
      [&params](SlotState& state, std::mt19937& random_engine, SearchRun& run) -> void {
        TabuSolver(state, params, random_engine, run).run();
      }
  );
}

}  // namespace cetp::slots::tabu_search
