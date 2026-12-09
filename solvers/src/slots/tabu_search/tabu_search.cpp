#include "slots/tabu_search/tabu_search.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

constexpr unsigned HIGH_WORD_SHIFT = 32U;
constexpr uint64_t SPLITMIX_GAMMA = 0x9e3779b97f4a7c15ULL;
constexpr unsigned SPLITMIX_SHIFT_1 = 30U;
constexpr uint64_t SPLITMIX_MULTIPLIER_1 = 0xbf58476d1ce4e5b9ULL;
constexpr unsigned SPLITMIX_SHIFT_2 = 27U;
constexpr uint64_t SPLITMIX_MULTIPLIER_2 = 0x94d049bb133111ebULL;
constexpr unsigned SPLITMIX_SHIFT_3 = 31U;

[[nodiscard]] auto saturating_multiply(int value, int multiplier) noexcept -> int {
  const int limit = INT_MAX / multiplier;
  return value > limit ? INT_MAX : value * multiplier;
}

[[nodiscard]] auto mix_exam_slot(int exam, int slot) noexcept -> uint64_t {
  uint64_t value = (uint64_t(uint32_t(exam)) << HIGH_WORD_SHIFT) ^ uint64_t(uint32_t(slot));
  value += SPLITMIX_GAMMA;
  value = (value ^ (value >> SPLITMIX_SHIFT_1)) * SPLITMIX_MULTIPLIER_1;
  value = (value ^ (value >> SPLITMIX_SHIFT_2)) * SPLITMIX_MULTIPLIER_2;
  return value ^ (value >> SPLITMIX_SHIFT_3);
}

[[nodiscard]] auto hash_schedule(const Vector<int>& assigned_slots) noexcept -> uint64_t {
  uint64_t digest = 0;
  for (int exam = 0; exam < assigned_slots.size(); ++exam) {
    digest ^= mix_exam_slot(exam, assigned_slots[exam]);
  }
  return digest;
}

struct IntBounds {
  int lower;
  int upper;
};

[[nodiscard]] auto clamp_rounded_int(double value, IntBounds bounds) noexcept -> int {
  const int64_t rounded = std::llround(value);
  return int(std::clamp(rounded, int64_t(bounds.lower), int64_t(bounds.upper)));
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
    const int low = clamp_rounded_int(current_min_, {.lower = base_min_, .upper = upper_cap_});
    const int high = clamp_rounded_int(current_max_, {.lower = low, .upper = upper_cap_});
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
  [[nodiscard]] auto best() noexcept -> CandidateChoice& { return best_; }
  [[nodiscard]] auto best() const noexcept -> const CandidateChoice& { return best_; }
  [[nodiscard]] auto fallback() noexcept -> CandidateChoice& { return fallback_; }
  [[nodiscard]] auto fallback() const noexcept -> const CandidateChoice& { return fallback_; }
  [[nodiscard]] auto fallback_expiry() const noexcept -> int64_t { return fallback_expiry_; }
  void set_fallback_expiry(int64_t expiry) noexcept { fallback_expiry_ = expiry; }

  [[nodiscard]] auto chosen() const noexcept -> const CandidateChoice* {
    if (best_.has_move()) {
      return &best_;
    }
    if (fallback_.has_move()) {
      return &fallback_;
    }
    return nullptr;
  }

  void reset() noexcept {
    best_.reset();
    fallback_.reset();
    fallback_expiry_ = INT64_MAX;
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
        reactive_tenure_(params, state.problem().num_exams),
        stagnation_(params.diversification_patience()) {
    if (params_.candidate_list_size() == 0) {
      state_.enable_delta_table();
    }
    reactive_tenure_.observe(state_.assigned_slots(), 0);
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
      improved = diversify_if_stagnated(improved, iteration);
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

  void consider_admissible(const NeighborhoodMove& candidate) {
    const double tolerance = SearchRun::improvement_tolerance(state_.penalty());
    if (!selection_.best().has_move()
        || candidate.delta < (selection_.best().move().delta - tolerance)) {
      selection_.best().record_winner(state_, candidate);
      return;
    }
    if (std::abs(candidate.delta - selection_.best().move().delta) <= tolerance) {
      selection_.best().consider_tie(state_, candidate, random_engine_);
    }
  }

  void consider_fallback(const NeighborhoodMove& candidate, int64_t expiry) {
    const double tolerance = SearchRun::improvement_tolerance(state_.penalty());
    const bool strictly_better =
        !selection_.fallback().has_move() || expiry < selection_.fallback_expiry()
        || (expiry == selection_.fallback_expiry()
            && candidate.delta < (selection_.fallback().move().delta - tolerance));
    if (strictly_better) {
      selection_.fallback().record_winner(state_, candidate);
      selection_.set_fallback_expiry(expiry);
      return;
    }
    if (expiry == selection_.fallback_expiry()
        && std::abs(candidate.delta - selection_.fallback().move().delta) <= tolerance) {
      selection_.fallback().consider_tie(state_, candidate, random_engine_);
    }
  }

  void evaluate_candidate(
      const NeighborhoodMove& candidate,
      int64_t iteration,
      double best_penalty
  ) {
    const int64_t expiry = move_tabu_expiry(candidate);
    if (expiry < iteration || meets_aspiration(candidate, best_penalty)) {
      consider_admissible(candidate);
      return;
    }
    if (!selection_.best().has_move()) {
      consider_fallback(candidate, expiry);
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
    const int tenure = reactive_tenure_.sample_tenure(random_engine_);
    apply_chosen_move(chosen->move(), chosen->kempe_chain(), iteration + int64_t(tenure));
    reactive_tenure_.observe(state_.assigned_slots(), iteration);
    return run_.record_candidate(state_);
  }

  void diversify_from_incumbent(int64_t iteration) {
    // Intentionally clear tabu and reactive cycle memory without re-tabuing perturbation moves
    // so the post-restart trajectory can immediately explore around the perturbed basin.
    tabu_until_.fill(0);
    reactive_tenure_.reset();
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
    reactive_tenure_.observe(state_.assigned_slots(), iteration);
  }

  [[nodiscard]] auto diversify_if_stagnated(bool improved, int64_t iteration) -> bool {
    if (!stagnation_.record(improved)) {
      return improved;
    }
    diversify_from_incumbent(iteration);
    return run_.record_candidate(state_);
  }

  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  SlotState& state_;
  const Params& params_;
  std::mt19937& random_engine_;
  SearchRun& run_;
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)

  Matrix<int64_t> tabu_until_;
  ReactiveTenure reactive_tenure_;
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
