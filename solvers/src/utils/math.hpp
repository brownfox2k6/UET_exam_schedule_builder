#pragma once

#include <cassert>
#include <cmath>

#include "utils/limits.hpp"

namespace cetp {

[[nodiscard]] inline auto is_integer(double value) noexcept -> bool {
  return std::isfinite(value) && std::trunc(value) == value;
}

/**
 * Computes `base^exponent` for a strictly positive finite `base` and finite `exponent`.
 * Uses binary exponentiation for integer exponents within `[-I32_MAX, I32_MAX]` and
 * `std::exp(exponent * std::log(base))` otherwise, avoiding `std::pow` overhead.
 */
[[nodiscard]] inline auto power(double base, double exponent) noexcept -> double {
  assert(base > 0.0 && std::isfinite(base));
  assert(std::isfinite(exponent));
  const double magnitude = std::abs(exponent);
  if (magnitude > double(I32_MAX) || !is_integer(magnitude)) {
    return std::exp(exponent * std::log(base));
  }
  auto remaining = int(magnitude);
  double result = 1.0;
  while (remaining > 0) {
    if (remaining % 2 == 1) {
      result *= base;
    }
    remaining /= 2;
    if (remaining > 0) {
      base *= base;
    }
  }
  return exponent < 0.0 ? (1.0 / result) : result;
}

}  // namespace cetp
