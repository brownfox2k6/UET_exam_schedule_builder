#pragma once

#include <cmath>
#include <cstdint>
#include <functional>

#include "domain/types.hpp"
#include "utils/limits.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/** Snapshot recorded whenever a search finds a new best penalty. */
struct ProgressPoint {
  double elapsed_seconds = 0.0;
  double penalty = INF;

  friend auto operator==(const ProgressPoint&, const ProgressPoint&) noexcept -> bool = default;
};

/** Progress callback; returning `false` requests early cancellation. */
using SlotProgressCallback =
    std::function<bool(int64_t iteration, double elapsed_seconds, double incumbent_penalty)>;

/** Output and benchmark telemetry of a slot-scheduling search or local-search run. */
struct SlotResult {
  Schedule schedule;
  double penalty = INF;
  double proximity_penalty = INF;
  double high_load_penalty = INF;
  double elapsed_seconds = 0.0;
  int64_t iterations = 0;
  bool is_stopped_early = false;
  Vector<ProgressPoint> history;

  /** Returns true if a feasible schedule was found. */
  [[nodiscard]] auto is_found() const noexcept -> bool { return !std::isinf(penalty); }

  friend auto operator==(const SlotResult&, const SlotResult&) -> bool = default;
};  // struct SlotResult

}  // namespace cetp::slots
