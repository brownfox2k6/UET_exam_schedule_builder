#pragma once

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

#include "evaluation/slot_evaluator.hpp"
#include "slots/search_budget.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

constexpr double MIN_PROGRESS_SPAN = 1e-12;

/** Converts an optional non-negative iteration/retry limit to `int64_t` (`INT64_MAX` if unset). */
[[nodiscard]] inline auto resolve_optional_limit(std::optional<int> limit) noexcept -> int64_t {
  return limit.has_value() ? int64_t(*limit) : INT64_MAX;
}

/** Normalizes `current_progress` within `[segment_start_progress, 1.0]` to `[0.0, 1.0]`. */
[[nodiscard]] inline auto normalize_segment_progress(
    double current_progress,
    double segment_start_progress
) noexcept -> double {
  const double remaining_span = std::max(MIN_PROGRESS_SPAN, 1.0 - segment_start_progress);
  return std::clamp((current_progress - segment_start_progress) / remaining_span, 0.0, 1.0);
}

/**
 * Tracks consecutive non-improving steps against an optional patience threshold.
 *
 * Resets automatically on improvement or whenever the patience limit is reached.
 */
class StagnationCounter {
public:
  explicit StagnationCounter(int patience = INT_MAX) noexcept
      : patience_(patience) {}

  /** Records one step outcome and returns `true` when stagnation reaches `patience`. */
  [[nodiscard]] auto record(bool improved) noexcept -> bool {
    if (patience_ == INT_MAX) {
      return false;
    }
    if (improved) {
      steps_ = 0;
      return false;
    }
    ++steps_;
    if (steps_ < patience_) {
      return false;
    }
    steps_ = 0;
    return true;
  }

  void reset() noexcept { steps_ = 0; }

private:
  int patience_;
  int steps_ = 0;
};

/** Throttling bitmasks controlling wall-clock budget checks and progress callback polling. */
struct PollingOptions {
  int clock_check_mask = 0;
  int callback_poll_mask = 0;
};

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

  [[nodiscard]] static auto improvement_tolerance(double reference) noexcept -> double {
    return std::max(MIN_IMPROVEMENT, MIN_IMPROVEMENT * std::abs(reference));
  }

  SearchRun(
      const evaluation::SlotEvaluator& evaluator,
      const SearchBudget& budget,
      const SlotProgressCallback& callback,
      PollingOptions polling = {}
  )
      : clock_(budget),
        callback_(&callback),
        evaluator_(&evaluator),
        polling_(polling) {
    assert(polling_.clock_check_mask >= 0);
    assert((polling_.clock_check_mask & (polling_.clock_check_mask + 1)) == 0);
    assert(polling_.callback_poll_mask >= 0);
    assert((polling_.callback_poll_mask & (polling_.callback_poll_mask + 1)) == 0);
  }

  SearchRun(
      const evaluation::SlotEvaluator&&,
      const SearchBudget&,
      const SlotProgressCallback&,
      PollingOptions = {}
  ) = delete;
  SearchRun(
      const evaluation::SlotEvaluator&,
      const SearchBudget&,
      const SlotProgressCallback&&,
      PollingOptions = {}
  ) = delete;
  SearchRun(
      const evaluation::SlotEvaluator&&,
      const SearchBudget&,
      const SlotProgressCallback&&,
      PollingOptions = {}
  ) = delete;

  [[nodiscard]] auto clock() const noexcept -> const SearchClock& { return clock_; }
  [[nodiscard]] auto best_schedule() const noexcept -> const Vector<int>& { return best_schedule_; }
  [[nodiscard]] auto best_penalty() const noexcept -> double { return best_penalty_; }
  [[nodiscard]] auto has_incumbent() const noexcept -> bool { return !std::isinf(best_penalty_); }
  [[nodiscard]] auto iterations() const noexcept -> int64_t { return iterations_; }
  [[nodiscard]] auto stopped_early() const noexcept -> bool { return stopped_early_; }

  /** Checks wall-clock budget expiration (throttled unless `force` is true) and marks
   * `stopped_early`. */
  [[nodiscard]] auto check_budget(bool force = false) noexcept -> bool {
    const std::optional<double> limit = clock_.time_limit();
    if (!limit.has_value()) {
      return false;
    }
    if (force || (iterations_ & int64_t(polling_.clock_check_mask)) == 0) {
      last_elapsed_seconds_ = clock_.elapsed_seconds();
      if (last_elapsed_seconds_ >= *limit) {
        stopped_early_ = true;
        return true;
      }
    }
    return false;
  }

  /**
   * Fraction of active time budget consumed as of the latest `check_budget()` sample,
   * clamped to [0, 1] (0 if no time limit).
   */
  [[nodiscard]] auto time_progress() const noexcept -> double {
    if (const std::optional<double> limit = clock_.time_limit(); limit.has_value()) {
      if (*limit <= 0.0) {
        return 1.0;
      }
      return std::clamp(last_elapsed_seconds_ / *limit, 0.0, 1.0);
    }
    return 0.0;
  }

  /**
   * Fraction of active iteration/time budget consumed so far (using the latest `check_budget()`
   * wall-clock sample), clamped to [0, 1].
   */
  [[nodiscard]] auto budget_progress(
      int64_t iteration,
      std::optional<int> max_iterations
  ) const noexcept -> double {
    double fraction = 0.0;
    if (max_iterations.has_value() && *max_iterations > 0) {
      fraction = double(iteration) / double(*max_iterations);
    }
    if (const std::optional<double> limit = clock_.time_limit(); limit.has_value()) {
      const double time_fraction = *limit <= 0.0 ? 1.0 : (last_elapsed_seconds_ / *limit);
      fraction = std::max(fraction, time_fraction);
    }
    return std::clamp(fraction, 0.0, 1.0);
  }

  /** Records the initial schedule before search begins and syncs exact penalty on `state`. */
  void record_initial(SlotState& state) {
    const double exact_penalty = evaluator_->evaluate_schedule(state.assigned_slots());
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
    const double tolerance = improvement_tolerance(best_penalty_);
    if (!is_first_incumbent && state.penalty() >= best_penalty_ - tolerance) {
      return false;
    }
    const double exact_penalty = evaluator_->evaluate_schedule(state.assigned_slots());
    state.sync_penalty(exact_penalty);
    if (!is_first_incumbent && exact_penalty >= best_penalty_ - tolerance) {
      return false;
    }
    best_schedule_ = state.assigned_slots();
    best_penalty_ = exact_penalty;
    history_.push_back({.elapsed_seconds = clock_.elapsed_seconds(), .penalty = best_penalty_});
    return true;
  }

  /**
   * Advances iteration counter and polls callback on improvement or when `callback_poll_mask`
   * matches. Returns `false` if cancelled by callback (setting `stopped_early`).
   */
  [[nodiscard]] auto step_iteration(bool improved) -> bool {
    ++iterations_;
    if (*callback_ && (improved || (iterations_ & int64_t(polling_.callback_poll_mask)) == 0)) {
      const double elapsed_seconds = clock_.elapsed_seconds();
      if (!(*callback_)(iterations_, elapsed_seconds, best_penalty_)) {
        stopped_early_ = true;
        return false;
      }
      last_elapsed_seconds_ = clock_.elapsed_seconds();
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
  PollingOptions polling_;

  Vector<int> best_schedule_;
  double best_penalty_ = INFINITY;
  double last_elapsed_seconds_ = 0.0;
  Vector<ProgressPoint> history_;
  int64_t iterations_ = 0;
  bool stopped_early_ = false;
};

}  // namespace cetp::slots
