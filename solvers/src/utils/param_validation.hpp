#pragma once

#include <cmath>
#include <optional>
#include <string_view>

#include "utils/exception.hpp"

namespace cetp {

/** Metadata describing a coupled `(lower, upper)` parameter pair for unified validation. */
struct BoundsSpec {
  std::string_view owner_label;
  std::string_view lower_name;
  std::string_view upper_name;
  bool strict_upper = false;
};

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

inline void require_finite_positive(double value, std::string_view label) {
  if (!std::isfinite(value) || value <= 0.0) {
    throw invalid_argument("{} must be finite and positive (got: {})", label, value);
  }
}

inline void require_optional_finite_positive(std::optional<double> value, std::string_view label) {
  if (value.has_value()) {
    require_finite_positive(*value, label);
  }
}

inline void require_finite_greater_than(
    double value,
    double min_exclusive,
    std::string_view label
) {
  if (!std::isfinite(value) || value <= min_exclusive) {
    throw invalid_argument("{} must be finite and > {} (got: {})", label, min_exclusive, value);
  }
}

inline void require_finite_at_least(double value, double min_inclusive, std::string_view label) {
  if (!std::isfinite(value) || value < min_inclusive) {
    throw invalid_argument("{} must be finite and >= {} (got: {})", label, min_inclusive, value);
  }
}

inline void require_positive_bounds(double lower, double upper, const BoundsSpec& spec) {
  const bool order_invalid = spec.strict_upper ? (lower >= upper) : (lower > upper);
  if (!std::isfinite(lower) || !std::isfinite(upper) || lower <= 0.0 || order_invalid) {
    const std::string_view comparator = spec.strict_upper ? "<" : "<=";
    throw invalid_argument(
        "{} bounds must satisfy 0 < {} {} {} < inf (got {}={}, {}={})",
        spec.owner_label,
        spec.lower_name,
        comparator,
        spec.upper_name,
        spec.lower_name,
        lower,
        spec.upper_name,
        upper
    );
  }
}

inline void require_non_negative_bounds(int lower, int upper, const BoundsSpec& spec) {
  const bool order_invalid = spec.strict_upper ? (lower >= upper) : (lower > upper);
  if (lower < 0 || order_invalid) {
    const std::string_view comparator = spec.strict_upper ? "<" : "<=";
    throw invalid_argument(
        "{} bounds must satisfy 0 <= {} {} {} (got {}={}, {}={})",
        spec.owner_label,
        spec.lower_name,
        comparator,
        spec.upper_name,
        spec.lower_name,
        lower,
        spec.upper_name,
        upper
    );
  }
}

}  // namespace cetp
