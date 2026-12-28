#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

#include "domain/types.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/core/tolerance.hpp"
#include "utils/limits.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/** Converts an optional non-negative iteration/retry limit to `int64_t` (`I64_MAX` if unset). */
[[nodiscard]] inline auto resolve_optional_limit(std::optional<int> limit) noexcept -> int64_t {
  return limit.has_value() ? int64_t(*limit) : I64_MAX;
}

/** Throttling bitmasks controlling wall-clock budget checks and progress callback polling. */
struct PollingOptions {
  int clock_check_mask = 0;
  int callback_poll_mask = 0;
};

/** Monotonic wall-clock tracker started when a solver begins execution. */
class SearchClock {
public:
  explicit SearchClock(const SearchBudget& budget = SearchBudget{}) noexcept
      : start_(std::chrono::steady_clock::now()),
        time_limit_(budget.time_limit()) {}

  [[nodiscard]] auto time_limit() const noexcept -> std::optional<double> { return time_limit_; }

  [[nodiscard]] auto elapsed_seconds() const noexcept -> double {
    const auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(now - start_).count();
  }

  [[nodiscard]] auto remaining_seconds() const noexcept -> std::optional<double> {
    return time_limit_.transform([this](double limit) -> double {
      return std::max(0.0, limit - elapsed_seconds());
    });
  }

  [[nodiscard]] auto is_expired() const noexcept -> bool {
    return time_limit_.has_value() && elapsed_seconds() >= *time_limit_;
  }

private:
  std::chrono::steady_clock::time_point start_;
  std::optional<double> time_limit_;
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
  SearchRun(
      const SearchBudget& budget,
      const SlotProgressCallback& callback,
      PollingOptions polling = {}
  ) noexcept
      : clock_(budget),
        callback_(&callback),
        polling_(polling) {
    assert(polling_.clock_check_mask >= 0);
    assert(std::has_single_bit(unsigned(polling_.clock_check_mask) + 1U));
    assert(polling_.callback_poll_mask >= 0);
    assert(std::has_single_bit(unsigned(polling_.callback_poll_mask) + 1U));
  }

  SearchRun(const SearchBudget&, const SlotProgressCallback&&, PollingOptions = {}) = delete;
  ~SearchRun() = default;
  SearchRun(const SearchRun&) = delete;
  auto operator=(const SearchRun&) -> SearchRun& = delete;
  SearchRun(SearchRun&&) = delete;
  auto operator=(SearchRun&&) -> SearchRun& = delete;

  [[nodiscard]] auto incumbent_penalty() const noexcept -> double { return incumbent_penalty_; }
  [[nodiscard]] auto is_stopped_early() const noexcept -> bool { return is_stopped_early_; }
  [[nodiscard]] auto has_time_limit() const noexcept -> bool {
    return clock_.time_limit().has_value();
  }
  [[nodiscard]] auto is_time_expired() const noexcept -> bool { return clock_.is_expired(); }

  /**
   * Returns a sub-budget reflecting the remaining wall-clock time, an unbounded `SearchBudget{}`
   * when no time limit is active, or `std::nullopt` once the budget is expired.
   */
  [[nodiscard]] auto remaining_budget() const -> std::optional<SearchBudget> {
    const std::optional<double> remaining = clock_.remaining_seconds();
    if (!remaining.has_value()) {
      return SearchBudget{};
    }
    if (*remaining <= 0.0) {
      return std::nullopt;
    }
    return SearchBudget(remaining);
  }

  void mark_budget_expired() noexcept { is_stopped_early_ = true; }

  /**
   * Checks wall-clock budget expiration (throttled unless `force` is true)
   * and marks `is_stopped_early`.
   */
  [[nodiscard]] auto is_budget_expired(bool force = false) noexcept -> bool {
    const std::optional<double> limit = clock_.time_limit();
    if (!limit.has_value()) {
      return false;
    }
    sample_elapsed_seconds(force);
    if (last_elapsed_seconds_ >= *limit) {
      is_stopped_early_ = true;
      return true;
    }
    return false;
  }

  /**
   * Fraction of active iteration/time budget consumed so far, clamped to [0, 1].
   * Shares throttled wall-clock sampling with `is_budget_expired()`.
   */
  [[nodiscard]] auto budget_progress(std::optional<int> num_iterations) noexcept -> double {
    double fraction = 0.0;
    if (num_iterations.has_value() && *num_iterations > 0) {
      fraction = std::clamp(double(iterations_) / double(*num_iterations), 0.0, 1.0);
    }
    return std::max(fraction, time_progress());
  }

  /**
   * Records the initial schedule before search begins, resynchronizing `state`'s exact penalty
   * breakdown automatically.
   */
  void record_initial(SlotState& state) {
    set_incumbent(state, state.recompute_exact_penalty_breakdown());
  }

  /** Restores the incumbent schedule into `state` if one exists and differs from `state`. */
  void restore_incumbent(SlotState& state) const {
    if (has_incumbent() && state.assigned_slots() != incumbent_schedule_) {
      state.load(incumbent_schedule_);
    }
  }

  /**
   * Evaluates a feasible candidate state against the current incumbent.
   * Resynchronizes `state` via `SlotState::recompute_exact_penalty_breakdown()` to prevent drift.
   */
  auto try_update_incumbent(SlotState& state) -> bool {
    if (!has_incumbent()) {
      set_incumbent(state, state.recompute_exact_penalty_breakdown());
      return true;
    }
    const double tolerance = penalty_tolerance(incumbent_penalty_);
    if (state.penalty() >= incumbent_penalty_ - tolerance) {
      return false;
    }
    const evaluation::PenaltyBreakdown breakdown = state.recompute_exact_penalty_breakdown();
    if (breakdown.total() >= incumbent_penalty_ - tolerance) {
      return false;
    }
    set_incumbent(state, breakdown);
    return true;
  }

  /**
   * Advances iteration counter and polls callback on improvement or when `callback_poll_mask`
   * matches. Returns `false` if cancelled by callback (setting `is_stopped_early`).
   */
  [[nodiscard]] auto step_iteration(bool improved) -> bool {
    ++iterations_;
    if (*callback_ && (improved || (iterations_ & int64_t(polling_.callback_poll_mask)) == 0)) {
      const double elapsed_seconds = clock_.elapsed_seconds();
      if (!(*callback_)(iterations_, elapsed_seconds, incumbent_penalty_)) {
        is_stopped_early_ = true;
        return false;
      }
      sample_elapsed_seconds(true);
    }
    return true;
  }

  [[nodiscard]] auto finalize() -> SlotResult {
    return {
        .schedule = std::move(incumbent_schedule_),
        .penalty = incumbent_penalty_,
        .proximity_penalty = incumbent_proximity_penalty_,
        .high_load_penalty = incumbent_high_load_penalty_,
        .elapsed_seconds = clock_.elapsed_seconds(),
        .iterations = iterations_,
        .is_stopped_early = is_stopped_early_,
        .history = std::move(history_),
    };
  }

private:
  [[nodiscard]] auto has_incumbent() const noexcept -> bool {
    return !std::isinf(incumbent_penalty_);
  }

  void sample_elapsed_seconds(bool force) noexcept {
    if (force || last_clock_sample_iteration_ < 0
        || ((iterations_ & int64_t(polling_.clock_check_mask)) == 0
            && last_clock_sample_iteration_ != iterations_)) {
      last_elapsed_seconds_ = clock_.elapsed_seconds();
      last_clock_sample_iteration_ = iterations_;
    }
  }

  [[nodiscard]] auto time_progress() noexcept -> double {
    if (const std::optional<double> limit = clock_.time_limit(); limit.has_value()) {
      sample_elapsed_seconds(false);
      return std::clamp(last_elapsed_seconds_ / *limit, 0.0, 1.0);
    }
    return 0.0;
  }

  void set_incumbent(const SlotState& state, evaluation::PenaltyBreakdown breakdown) {
    incumbent_schedule_ = state.assigned_slots();
    incumbent_penalty_ = breakdown.total();
    incumbent_proximity_penalty_ = breakdown.proximity_penalty;
    incumbent_high_load_penalty_ = breakdown.high_load_penalty;
    history_.push_back(
        {.elapsed_seconds = clock_.elapsed_seconds(), .penalty = incumbent_penalty_}
    );
  }

  SearchClock clock_;
  const SlotProgressCallback* callback_ = nullptr;
  PollingOptions polling_;

  Schedule incumbent_schedule_;
  double incumbent_penalty_ = INF;
  double incumbent_proximity_penalty_ = INF;
  double incumbent_high_load_penalty_ = INF;
  double last_elapsed_seconds_ = 0.0;
  int64_t last_clock_sample_iteration_ = -1;
  Vector<ProgressPoint> history_;
  int64_t iterations_ = 0;
  bool is_stopped_early_ = false;
};

}  // namespace cetp::slots
