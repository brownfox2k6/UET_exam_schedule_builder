#pragma once

#include <algorithm>
#include <cmath>

namespace cetp::slots {

inline constexpr double MIN_IMPROVEMENT = 1e-12;

/** Relative-plus-absolute numerical tolerance used to compare Stage-1 penalty deltas. */
[[nodiscard]] inline auto improvement_tolerance(double reference) noexcept -> double {
  return std::max(MIN_IMPROVEMENT, MIN_IMPROVEMENT * std::abs(reference));
}

}  // namespace cetp::slots
