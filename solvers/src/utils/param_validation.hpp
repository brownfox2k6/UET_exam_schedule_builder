#pragma once

#include <cmath>
#include <optional>
#include <string_view>

#include "utils/exception.hpp"

namespace cetp {

/** Metadata describing a coupled `(lower, upper)` parameter pair for unified validation. */
struct BoundsConstraint {
  std::string_view owner_label;
  std::string_view lower_name;
  std::string_view upper_name;
  bool is_strict_upper = false;
};

namespace detail {

template <typename Value>
inline void require_bounds_order(
    Value lower,
    Value upper,
    bool is_domain_invalid,
    std::string_view lower_bound_text,
    std::string_view upper_bound_suffix,
    const BoundsConstraint& constraint
) {
  const bool is_order_invalid = constraint.is_strict_upper ? (lower >= upper) : (lower > upper);
  if (is_domain_invalid || is_order_invalid) {
    const std::string_view comparator = constraint.is_strict_upper ? "<" : "<=";
    throw invalid_argument(
        "{} bounds must satisfy {} {} {} {}{} (got {}={}, {}={})",
        constraint.owner_label,
        lower_bound_text,
        constraint.lower_name,
        comparator,
        constraint.upper_name,
        upper_bound_suffix,
        constraint.lower_name,
        lower,
        constraint.upper_name,
        upper
    );
  }
}

}  // namespace detail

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

inline void require_half_open_unit_interval(double value, std::string_view label) {
  if (!std::isfinite(value) || value < 0.0 || value >= 1.0) {
    throw invalid_argument("{} must be finite and in [0, 1) (got: {})", label, value);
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

inline void require_finite_in_range(
    double value,
    double min_inclusive,
    double max_inclusive,
    std::string_view label
) {
  if (!std::isfinite(value) || value < min_inclusive || value > max_inclusive) {
    throw invalid_argument(
        "{} must be finite and in [{}, {}] (got: {})", label, min_inclusive, max_inclusive, value
    );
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

inline void require_positive_bounds(
    double lower,
    double upper,
    const BoundsConstraint& constraint
) {
  const bool is_domain_invalid = !std::isfinite(lower) || !std::isfinite(upper) || lower <= 0.0;
  detail::require_bounds_order(lower, upper, is_domain_invalid, "0 <", " < inf", constraint);
}

inline void require_non_negative_bounds(int lower, int upper, const BoundsConstraint& constraint) {
  detail::require_bounds_order(lower, upper, lower < 0, "0 <=", "", constraint);
}

}  // namespace cetp
