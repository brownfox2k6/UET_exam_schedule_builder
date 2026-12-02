#pragma once

#include <cmath>
#include <utility>

#include "evaluation/slot_evaluator.hpp"
#include "slots/search_budget.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/**
 * Shared execution harness for slot-scheduling metaheuristics.
 *
 * Manages the wall-clock `SearchClock`, incumbent tracking with exact penalty verification,
 * monotone `ProgressPoint` history, progress callback polling, and early-stop bookkeeping.
 * Holds a non-owning pointer to `SlotProgressCallback` so nanobind callbacks are never copied or
 * destroyed while the Python GIL is released.
 */
class SearchRun {
public:
  static constexpr double MIN_IMPROVEMENT = 1e-12;

  explicit SearchRun(
      const SearchBudget& budget = SearchBudget{},
      const SlotProgressCallback* callback = nullptr,
      const evaluation::SlotEvaluator* evaluator = nullptr,
      int clock_check_mask = 0,
      int callback_poll_mask = 0
  )
      : clock_(budget),
        callback_(callback),
        evaluator_(evaluator),
        clock_check_mask_(clock_check_mask),
        callback_poll_mask_(callback_poll_mask) {}

  [[nodiscard]] auto clock() const noexcept -> const SearchClock& { return clock_; }
  [[nodiscard]] auto best_penalty() const noexcept -> double { return best_penalty_; }
  [[nodiscard]] auto has_incumbent() const noexcept -> bool { return !std::isinf(best_penalty_); }
  [[nodiscard]] auto iterations() const noexcept -> int { return iterations_; }
  [[nodiscard]] auto stopped_early() const noexcept -> bool { return stopped_early_; }

  /** Checks wall-clock budget expiration (throttled unless `force` is true) and marks
   * `stopped_early`. */
  [[nodiscard]] auto check_budget(bool force = false) noexcept -> bool {
    if ((force || (iterations_ & clock_check_mask_) == 0) && clock_.is_expired()) {
      stopped_early_ = true;
      return true;
    }
    return false;
  }

  /** Records the initial schedule before search begins and syncs exact penalty on `state`. */
  void record_initial(SlotState& state) {
    const double exact_penalty = evaluator_ != nullptr
                                     ? evaluator_->evaluate_schedule(state.assigned_slots())
                                     : state.penalty();
    state.sync_penalty(exact_penalty);
    best_schedule_ = state.assigned_slots();
    best_penalty_ = exact_penalty;
    history_.push_back({.elapsed_seconds = clock_.elapsed_seconds(), .penalty = best_penalty_});
  }

  /**
   * Evaluates a feasible candidate state against the current incumbent.
   * Recomputes exact penalty via `evaluator_` and synchronizes `state` to prevent drift.
   */
  auto record_candidate(SlotState& state) -> bool {
    const bool is_first_incumbent = !has_incumbent();
    if (!is_first_incumbent && state.penalty() >= best_penalty_ - MIN_IMPROVEMENT) {
      return false;
    }
    const double exact_penalty = evaluator_ != nullptr
                                     ? evaluator_->evaluate_schedule(state.assigned_slots())
                                     : state.penalty();
    state.sync_penalty(exact_penalty);
    if (!is_first_incumbent && exact_penalty >= best_penalty_) {
      return false;
    }
    best_schedule_ = state.assigned_slots();
    best_penalty_ = exact_penalty;
    history_.push_back({.elapsed_seconds = clock_.elapsed_seconds(), .penalty = best_penalty_});
    return true;
  }

  /**
   * Advances iteration counter and polls callback on improvement or when `callback_poll_mask_`
   * matches. Returns `false` if cancelled by callback (setting `stopped_early`).
   */
  [[nodiscard]] auto step_iteration(bool improved) -> bool {
    ++iterations_;
    if (callback_ != nullptr && *callback_
        && (improved || (iterations_ & callback_poll_mask_) == 0)) {
      if (!(*callback_)(iterations_, clock_.elapsed_seconds(), best_penalty_)) {
        stopped_early_ = true;
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] auto finalize() -> SlotResult {
    return {
        .schedule = std::move(best_schedule_),
        .penalty = best_penalty_,
        .elapsed_seconds = clock_.elapsed_seconds(),
        .iterations = iterations_,
        .stopped_early = stopped_early_,
        .history = std::move(history_),
    };
  }

private:
  SearchClock clock_;
  const SlotProgressCallback* callback_ = nullptr;
  const evaluation::SlotEvaluator* evaluator_ = nullptr;
  int clock_check_mask_ = 0;
  int callback_poll_mask_ = 0;

  Vector<int> best_schedule_;
  double best_penalty_ = INFINITY;
  Vector<ProgressPoint> history_;
  int iterations_ = 0;
  bool stopped_early_ = false;
};

}  // namespace cetp::slots
