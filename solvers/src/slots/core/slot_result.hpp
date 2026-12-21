#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

#include "domain/types.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/** Snapshot recorded whenever a search finds a new best penalty. */
struct ProgressPoint {
  double elapsed_seconds = 0.0;
  double penalty = INFINITY;

  friend auto operator==(const ProgressPoint&, const ProgressPoint&) noexcept -> bool = default;
};

/** Progress callback; returning `false` requests early cancellation. */
using SlotProgressCallback =
    std::function<bool(int64_t iteration, double elapsed_seconds, double best_penalty)>;

/** Output and benchmark telemetry of a slot-scheduling search or local-search run. */
struct SlotResult {
  // NOLINTBEGIN(*-non-private-*)
  Schedule schedule;
  double penalty = INFINITY;
  double proximity_penalty = INFINITY;
  double high_load_penalty = INFINITY;
  double elapsed_seconds = 0.0;
  int64_t iterations = 0;
  bool stopped_early = false;
  Vector<ProgressPoint> history;
  // NOLINTEND(*-non-private-*)

  /** Returns true if a valid schedule was found. */
  [[nodiscard]] auto found() const noexcept -> bool { return !std::isinf(penalty); }

  friend auto operator==(const SlotResult&, const SlotResult&) -> bool = default;
};  // struct SlotResult

/** Input fields for constructing a `SlotResult` with optional penalty decomposition. */
struct SlotResultInput {
  Schedule schedule;
  double penalty = INFINITY;
  double elapsed_seconds = 0.0;
  int64_t iterations = 0;
  bool stopped_early = false;
  Vector<ProgressPoint> history;
  std::optional<double> proximity_penalty;
  std::optional<double> high_load_penalty;
};

/**
 * Constructs a `SlotResult`, resolving omitted `proximity_penalty` / `high_load_penalty` terms so
 * finite schedules satisfy `proximity_penalty + high_load_penalty == penalty` and unfound
 * (`INFINITY`) schedules keep both terms at `INFINITY`.
 */
[[nodiscard]] inline auto make_slot_result(SlotResultInput input) -> SlotResult {
  double resolved_proximity = INFINITY;
  double resolved_high_load = INFINITY;
  if (input.proximity_penalty.has_value() && input.high_load_penalty.has_value()) {
    resolved_proximity = *input.proximity_penalty;
    resolved_high_load = *input.high_load_penalty;
  } else if (input.proximity_penalty.has_value()) {
    resolved_proximity = *input.proximity_penalty;
    resolved_high_load =
        std::isinf(input.penalty) ? INFINITY : (input.penalty - *input.proximity_penalty);
  } else if (input.high_load_penalty.has_value()) {
    resolved_high_load = *input.high_load_penalty;
    resolved_proximity =
        std::isinf(input.penalty) ? INFINITY : (input.penalty - *input.high_load_penalty);
  } else if (!std::isinf(input.penalty)) {
    resolved_proximity = input.penalty;
    resolved_high_load = 0.0;
  }
  return {
      .schedule = std::move(input.schedule),
      .penalty = input.penalty,
      .proximity_penalty = resolved_proximity,
      .high_load_penalty = resolved_high_load,
      .elapsed_seconds = input.elapsed_seconds,
      .iterations = input.iterations,
      .stopped_early = input.stopped_early,
      .history = std::move(input.history),
  };
}

}  // namespace cetp::slots
