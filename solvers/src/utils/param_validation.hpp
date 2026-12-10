#pragma once

#include <cmath>
#include <optional>
#include <string_view>

#include "utils/exception.hpp"
#include "utils/vector.hpp"

namespace cetp {

inline void require_nonempty(std::string_view value, std::string_view label) {
  if (value.empty()) {
    throw invalid_argument("{} must not be empty", label);
  }
}

template <typename T>
inline void require_nonempty(Vector<T>& values, std::string_view label) {
  if (values.empty()) {
    throw invalid_argument("{} must not be empty", label);
  }
}

inline void require_positive(int value, std::string_view label) {
  if (value <= 0) {
    throw invalid_argument("{} must be positive (got: {})", label, value);
  }
}

inline void require_optional_positive(std::optional<int> value, std::string_view label) {
  if (value.has_value() && *value <= 0) {
    throw invalid_argument("{} must be positive or None (got: {})", label, *value);
  }
}

inline void require_optional_non_negative(std::optional<int> value, std::string_view label) {
  if (value.has_value() && *value < 0) {
    throw invalid_argument("{} must be non-negative or None (got: {})", label, *value);
  }
}

inline void require_unit_interval(double value, std::string_view label) {
  if (!std::isfinite(value) || value < 0.0 || value > 1.0) {
    throw invalid_argument("{} must be finite and in [0, 1] (got: {})", label, value);
  }
}

inline void require_optional_open_unit_interval(
    std::optional<double> value,
    std::string_view label
) {
  if (value.has_value() && (!std::isfinite(*value) || *value <= 0.0 || *value >= 1.0)) {
    throw invalid_argument("{} must be finite and in (0, 1) or None (got: {})", label, *value);
  }
}

inline void require_finite_non_negative(double value, std::string_view label) {
  if (!std::isfinite(value) || value < 0.0) {
    throw invalid_argument("{} must be finite and non-negative (got: {})", label, value);
  }
}

}  // namespace cetp
