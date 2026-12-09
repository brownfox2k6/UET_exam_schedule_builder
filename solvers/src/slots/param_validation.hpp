#pragma once

#include <cmath>
#include <format>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace cetp::slots {

inline void require_positive(int value, std::string_view label) {
  if (value <= 0) {
    throw std::invalid_argument(std::format("{} must be positive (got: {})", label, value));
  }
}

inline void require_non_negative(int value, std::string_view label) {
  if (value < 0) {
    throw std::invalid_argument(std::format("{} must be non-negative (got: {})", label, value));
  }
}

inline void require_optional_positive(std::optional<int> value, std::string_view label) {
  if (value.has_value() && *value <= 0) {
    throw std::invalid_argument(
        std::format("{} must be positive or None (got: {})", label, *value)
    );
  }
}

inline void require_optional_non_negative(std::optional<int> value, std::string_view label) {
  if (value.has_value() && *value < 0) {
    throw std::invalid_argument(
        std::format("{} must be non-negative or None (got: {})", label, *value)
    );
  }
}

inline void require_unit_interval(double value, std::string_view label) {
  if (!std::isfinite(value) || value < 0.0 || value > 1.0) {
    throw std::invalid_argument(
        std::format("{} must be finite and in [0, 1] (got: {})", label, value)
    );
  }
}

inline void require_open_unit_interval(double value, std::string_view label) {
  if (!std::isfinite(value) || value <= 0.0 || value >= 1.0) {
    throw std::invalid_argument(
        std::format("{} must be finite and in (0, 1) (got: {})", label, value)
    );
  }
}

inline void require_optional_open_unit_interval(
    std::optional<double> value,
    std::string_view label
) {
  if (value.has_value() && (!std::isfinite(*value) || *value <= 0.0 || *value >= 1.0)) {
    throw std::invalid_argument(
        std::format("{} must be finite and in (0, 1) or None (got: {})", label, *value)
    );
  }
}

inline void require_finite_non_negative(double value, std::string_view label) {
  if (!std::isfinite(value) || value < 0.0) {
    throw std::invalid_argument(
        std::format("{} must be finite and non-negative (got: {})", label, value)
    );
  }
}

inline void require_finite_positive(double value, std::string_view label) {
  if (!std::isfinite(value) || value <= 0.0) {
    throw std::invalid_argument(
        std::format("{} must be finite and positive (got: {})", label, value)
    );
  }
}

}  // namespace cetp::slots
