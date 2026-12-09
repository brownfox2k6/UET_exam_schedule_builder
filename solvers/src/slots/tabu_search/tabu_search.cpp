#include "slots/tabu_search/tabu_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <unordered_map>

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
constexpr double REACTIVE_INCREASE_FACTOR = 1.2;
constexpr double REACTIVE_DECREASE_FACTOR = 0.9;
constexpr int REACTIVE_TENURE_CAP_MULTIPLIER = 4;
constexpr int MIN_REACTIVE_DECAY_WINDOW = 20;
constexpr size_t MAX_REACTIVE_HISTORY = 4096;

[[nodiscard]] auto saturating_multiply(int value, int multiplier) noexcept -> int {
  const int limit = std::numeric_limits<int>::max() / multiplier;
  return std::min(value, limit) * multiplier;
}

[[nodiscard]] auto mix_exam_slot(int exam, int slot) noexcept -> uint64_t {
  // NOLINTBEGIN(*-magic-numbers)
  uint64_t value = (uint64_t(uint32_t(exam)) << 32) ^ uint64_t(uint32_t(slot));
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
  // NOLINTEND(*-magic-numbers)
}

[[nodiscard]] auto hash_schedule(const Vector<int>& assigned_slots) noexcept -> uint64_t {
  uint64_t digest = 0;
  for (int exam = 0; exam < assigned_slots.size(); ++exam) {
    digest ^= mix_exam_slot(exam, assigned_slots[exam]);
  }
  return digest;
}

class ReactiveTenure {
public:
  ReactiveTenure(const Params& params, int num_exams)
      : enabled_(params.reactive_tenure()),
        base_min_(params.min_tenure()),
        base_max_(params.max_tenure()),
        upper_cap_(
            std::max(
                saturating_multiply(params.max_tenure(), REACTIVE_TENURE_CAP_MULTIPLIER),
                num_exams
            )
        ),
        current_min_(double(params.min_tenure())),
        current_max_(double(params.max_tenure())) {}

  [[nodiscard]] auto sample_tenure(std::mt19937& random_engine) const -> int {
    const int low = std::clamp(int(std::lround(current_min_)), base_min_, upper_cap_);
    const int high = std::clamp(int(std::lround(current_max_)), low, upper_cap_);
    return random_int_inclusive(random_engine, low, high);
  }

  void observe(const Vector<int>& assigned_slots, int64_t iteration) {
    if (!enabled_) {
      return;
    }
    if (last_seen_.size() >= MAX_REACTIVE_HISTORY) {
      last_seen_.clear();
    }
    const uint64_t digest = hash_schedule(assigned_slots);
    const auto [entry, inserted] = last_seen_.emplace(digest, iteration);
    const int64_t cycle_window = std::max<int64_t>(2 * int64_t(std::ceil(current_max_)), 2);
    if (!inserted && (iteration - entry->second) <= cycle_window) {
      entry->second = iteration;
      current_min_ = std::min(
          double(upper_cap_),
          std::max(current_min_ + 1.0, current_min_ * REACTIVE_INCREASE_FACTOR)
      );
      current_max_ = std::min(
          double(upper_cap_),
          std::max(current_max_ + 1.0, current_max_ * REACTIVE_INCREASE_FACTOR)
      );
      steps_without_repeat_ = 0;
      return;
    }
    entry->second = iteration;
    ++steps_without_repeat_;
    const int64_t decay_window =
        std::max<int64_t>(2 * int64_t(base_max_), MIN_REACTIVE_DECAY_WINDOW);
    if (steps_without_repeat_ >= decay_window) {
      current_min_ = std::max(double(base_min_), current_min_ * REACTIVE_DECREASE_FACTOR);
      current_max_ = std::max(double(base_max_), current_max_ * REACTIVE_DECREASE_FACTOR);
      steps_without_repeat_ = 0;
    }
  }

  void reset() {
    last_seen_.clear();
    current_min_ = double(base_min_);
    current_max_ = double(base_max_);
    steps_without_repeat_ = 0;
  }

private:
  bool enabled_ = false;
  int base_min_ = 0;
  int base_max_ = 0;
  int upper_cap_ = 0;
  double current_min_ = 0.0;
  double current_max_ = 0.0;
  int64_t steps_without_repeat_ = 0;
  std::unordered_map<uint64_t, int64_t> last_seen_;
};

struct SelectionState {
  // NOLINTBEGIN(*-non-private-*)
  std::optional<NeighborhoodMove> best;
  SlotState::KempeChain best_kempe_chain;
  int tie_count = 0;

  std::optional<NeighborhoodMove> fallback;
  SlotState::KempeChain fallback_kempe_chain;
  int64_t fallback_expiry = INT64_MAX;
  int fallback_tie_count = 0;
  // NOLINTEND(*-non-private-*)
};

struct SearchContext {
  // NOLINTBEGIN(*-non-private-*, cppcoreguidelines-avoid-const-or-ref-data-members)
  SlotState& state;
  const Matrix<int64_t>& tabu_until;
  std::mt19937& random_engine;
  int64_t iteration = 0;
  double best_penalty = 0.0;
  // NOLINTEND(*-non-private-*, cppcoreguidelines-avoid-const-or-ref-data-members)
};

[[nodiscard]] auto move_tabu_expiry(const SearchContext& context, const NeighborhoodMove& move)
    -> int64_t {
  switch (move.kind) {
  case MoveKind::SINGLE_MOVE:
    return context.tabu_until[move.exam_1, move.target_slot];
  case MoveKind::KEMPE_CHAIN: {
    const Span<const int> exams = context.state.prepared_kempe_exams();
    const Span<const int> destination_slots = context.state.prepared_kempe_destination_slots();
    int64_t max_expiry = 0;
    for (int index = 0; index < exams.size(); ++index) {
      max_expiry = std::max(max_expiry, context.tabu_until[exams[index], destination_slots[index]]);
    }
    return max_expiry;
  }
  case MoveKind::SWAP: {
    const int slot_1 = context.state.assigned_slot(move.exam_1);
    const int slot_2 = context.state.assigned_slot(move.exam_2);
    return std::max(
        context.tabu_until[move.exam_1, slot_2],
        context.tabu_until[move.exam_2, slot_1]
    );
  }
  }
  return 0;
}

[[nodiscard]] auto meets_aspiration(const SearchContext& context, const NeighborhoodMove& move)
    -> bool {
  return (context.state.penalty() + move.delta)
         < (context.best_penalty - SearchRun::improvement_tolerance(context.best_penalty));
}

void consider_admissible(
    const SlotState& state,
    SelectionState& selection,
    const NeighborhoodMove& candidate,
    std::mt19937& random_engine
) {
  const double tolerance = SearchRun::improvement_tolerance(state.penalty());
  auto accept_best = [&]() -> void {
    selection.best = candidate;
    if (candidate.kind == MoveKind::KEMPE_CHAIN) {
      state.copy_prepared_kempe_chain(selection.best_kempe_chain);
    }
  };

  if (!selection.best.has_value() || candidate.delta < (selection.best->delta - tolerance)) {
    accept_best();
    selection.tie_count = 1;
    return;
  }
  if (std::abs(candidate.delta - selection.best->delta) <= tolerance) {
    ++selection.tie_count;
    if (random_int(random_engine, 0, selection.tie_count) == 0) {
      accept_best();
    }
  }
}

void consider_fallback(
    const SlotState& state,
    SelectionState& selection,
    const NeighborhoodMove& candidate,
    int64_t expiry,
    std::mt19937& random_engine
) {
  const double tolerance = SearchRun::improvement_tolerance(state.penalty());
  auto accept_fallback = [&]() -> void {
    selection.fallback = candidate;
    selection.fallback_expiry = expiry;
    if (candidate.kind == MoveKind::KEMPE_CHAIN) {
      state.copy_prepared_kempe_chain(selection.fallback_kempe_chain);
    }
  };

  const bool strictly_better = !selection.fallback.has_value() || expiry < selection.fallback_expiry
                               || (expiry == selection.fallback_expiry
                                   && candidate.delta < (selection.fallback->delta - tolerance));
  if (strictly_better) {
    accept_fallback();
    selection.fallback_tie_count = 1;
    return;
  }
  if (expiry == selection.fallback_expiry
      && std::abs(candidate.delta - selection.fallback->delta) <= tolerance) {
    ++selection.fallback_tie_count;
    if (random_int(random_engine, 0, selection.fallback_tie_count) == 0) {
      accept_fallback();
    }
  }
}

void evaluate_candidate(
    const SearchContext& context,
    SelectionState& selection,
    const NeighborhoodMove& candidate
) {
  const int64_t expiry = move_tabu_expiry(context, candidate);
  if (expiry < context.iteration || meets_aspiration(context, candidate)) {
    consider_admissible(context.state, selection, candidate, context.random_engine);
    return;
  }
  if (!selection.best.has_value()) {
    consider_fallback(context.state, selection, candidate, expiry, context.random_engine);
  }
}

void select_exhaustive_1_move(const SearchContext& context, SelectionState& selection) {
  const SlotState& state = context.state;
  for (int exam : state.problem().exams()) {
    const int current_slot = state.assigned_slot(exam);
    for (int new_slot : state.conflict_free_slots(exam)) {
      if (new_slot != current_slot && state.can_fit_capacity(exam, new_slot)) {
        const NeighborhoodMove candidate{
            .kind = MoveKind::SINGLE_MOVE,
            .exam_1 = exam,
            .target_slot = new_slot,
            .delta = state.delta_penalty(exam, new_slot),
        };
        evaluate_candidate(context, selection, candidate);
      }
    }
  }
}

void select_sampled_move(
    const SearchContext& context,
    const Params& params,
    SelectionState& selection
) {
  const int target_candidates = params.candidate_list_size();
  const int max_attempts = saturating_multiply(target_candidates, MAX_SAMPLE_ATTEMPT_MULTIPLIER);
  int feasible_found = 0;
  for (int attempt = 0; attempt < max_attempts && feasible_found < target_candidates; ++attempt) {
    const std::optional<NeighborhoodMove> candidate =
        sample_neighborhood_move(context.state, params.move_probabilities(), context.random_engine);
    if (candidate.has_value()) {
      ++feasible_found;
      evaluate_candidate(context, selection, *candidate);
    }
  }
}

void select_best_candidate(
    const SearchContext& context,
    const Params& params,
    SelectionState& selection
) {
  selection.best.reset();
  selection.tie_count = 0;
  selection.fallback.reset();
  selection.fallback_expiry = INT64_MAX;
  selection.fallback_tie_count = 0;
  if (params.candidate_list_size() == 0) {
    select_exhaustive_1_move(context, selection);
    return;
  }
  select_sampled_move(context, params, selection);
}

void mark_tabu(Matrix<int64_t>& tabu_until, int exam, int slot, int64_t expiry) {
  tabu_until[exam, slot] = std::max(tabu_until[exam, slot], expiry);
}

void apply_chosen_move(
    SlotState& state,
    Matrix<int64_t>& tabu_until,
    const NeighborhoodMove& move,
    const SlotState::KempeChain& kempe_chain,
    int64_t tabu_expiry
) {
  switch (move.kind) {
  case MoveKind::SINGLE_MOVE: {
    const int old_slot = state.assigned_slot(move.exam_1);
    state.apply_move(move.exam_1, move.target_slot, move.delta);
    mark_tabu(tabu_until, move.exam_1, old_slot, tabu_expiry);
    return;
  }
  case MoveKind::SWAP: {
    const int slot_1 = state.assigned_slot(move.exam_1);
    const int slot_2 = state.assigned_slot(move.exam_2);
    state.apply_swap(move.exam_1, move.exam_2, move.delta);
    mark_tabu(tabu_until, move.exam_1, slot_1, tabu_expiry);
    mark_tabu(tabu_until, move.exam_2, slot_2, tabu_expiry);
    return;
  }
  case MoveKind::KEMPE_CHAIN: {
    for (int exam : kempe_chain.exams) {
      mark_tabu(tabu_until, exam, state.assigned_slot(exam), tabu_expiry);
    }
    state.apply_kempe_chain(kempe_chain, move.delta);
    return;
  }
  }
}

struct TabuRunContext {
  // NOLINTBEGIN(*-non-private-*, cppcoreguidelines-avoid-const-or-ref-data-members)
  SlotState& state;
  Matrix<int64_t>& tabu_until;
  ReactiveTenure& reactive_tenure;
  SearchRun& run;
  const Params& params;
  std::mt19937& random_engine;
  int64_t stagnation_iterations = 0;
  // NOLINTEND(*-non-private-*, cppcoreguidelines-avoid-const-or-ref-data-members)

  [[nodiscard]] auto make_search_context(int64_t iteration) const noexcept -> SearchContext {
    return {
        .state = state,
        .tabu_until = tabu_until,
        .random_engine = random_engine,
        .iteration = iteration,
        .best_penalty = run.best_penalty(),
    };
  }

  [[nodiscard]] auto commit_selection(const SelectionState& selection, int64_t iteration) -> bool {
    const NeighborhoodMove* chosen = nullptr;
    const SlotState::KempeChain* chosen_chain = nullptr;
    if (selection.best.has_value()) {
      chosen = &*selection.best;
      chosen_chain = &selection.best_kempe_chain;
    } else if (selection.fallback.has_value()) {
      chosen = &*selection.fallback;
      chosen_chain = &selection.fallback_kempe_chain;
    }
    if (chosen == nullptr) {
      return false;
    }
    const int tenure = reactive_tenure.sample_tenure(random_engine);
    apply_chosen_move(state, tabu_until, *chosen, *chosen_chain, iteration + int64_t(tenure));
    reactive_tenure.observe(state.assigned_slots(), iteration);
    return run.record_candidate(state);
  }

  void diversify_from_incumbent() {
    if (run.has_incumbent()) {
      state.load(run.best_schedule());
    }
    // Intentionally clear tabu and reactive cycle memory without re-tabuing perturbation moves
    // so the post-restart trajectory can immediately explore around the perturbed basin.
    tabu_until.fill(0);
    reactive_tenure.reset();
    perturb_state(
        state,
        params.move_probabilities(),
        {
            .target_moves = DIVERSIFICATION_PERTURB_MOVES,
            .max_attempts = DIVERSIFICATION_MAX_ATTEMPTS,
        },
        random_engine
    );
  }

  [[nodiscard]] auto diversify_if_stagnated(bool improved) -> bool {
    const std::optional<int> patience = params.diversification_patience();
    if (!patience.has_value()) {
      return improved;
    }
    if (improved) {
      stagnation_iterations = 0;
      return true;
    }
    ++stagnation_iterations;
    if (stagnation_iterations < *patience) {
      return false;
    }
    diversify_from_incumbent();
    stagnation_iterations = 0;
    return run.record_candidate(state);
  }
};

void run_tabu_loop(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& run
) {
  const ProblemData& problem = state.problem();
  if (params.candidate_list_size() == 0) {
    state.enable_delta_table();
  }
  Matrix<int64_t> tabu_until(problem.num_exams, problem.num_slots, 0);
  ReactiveTenure reactive_tenure(params, problem.num_exams);
  SelectionState selection;
  TabuRunContext run_context{
      .state = state,
      .tabu_until = tabu_until,
      .reactive_tenure = reactive_tenure,
      .run = run,
      .params = params,
      .random_engine = random_engine,
  };

  const std::optional<int> max_iterations = params.num_iters();
  for (int64_t iteration = 1; !max_iterations.has_value() || iteration <= *max_iterations;
       ++iteration) {
    if (run.check_budget()) {
      break;
    }

    select_best_candidate(run_context.make_search_context(iteration), params, selection);

    bool improved = run_context.commit_selection(selection, iteration);
    improved = run_context.diversify_if_stagnated(improved);
    if (!run.step_iteration(improved)) {
      break;
    }
  }
}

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
        run_tabu_loop(state, params, random_engine, run);
      }
  );
}

}  // namespace cetp::slots::tabu_search
