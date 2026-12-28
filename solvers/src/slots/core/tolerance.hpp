#pragma once

#include <algorithm>
#include <cmath>

namespace cetp::slots {

inline constexpr double PENALTY_TOLERANCE = 1e-12;

/** Relative-plus-absolute numerical tolerance used to compare Stage-1 penalty values. */
[[nodiscard]] inline auto penalty_tolerance(double reference) noexcept -> double {
  return std::max(PENALTY_TOLERANCE, PENALTY_TOLERANCE * std::abs(reference));
}

}  // namespace cetp::slots
