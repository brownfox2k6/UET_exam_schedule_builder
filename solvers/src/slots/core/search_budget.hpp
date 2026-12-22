#pragma once

#include <optional>
#include <string_view>

#include "utils/exception.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots {

/** Shared stopping budget across slot-scheduling solvers for fair wall-clock benchmarking. */
class SearchBudget {
public:
  explicit SearchBudget(std::optional<double> time_limit = std::nullopt) {
    set_time_limit(time_limit);
  }

  [[nodiscard]] auto time_limit() const noexcept -> std::optional<double> { return time_limit_; }

  void set_time_limit(std::optional<double> time_limit) {
    require_optional_finite_positive(time_limit, "SearchBudget.time_limit");
    time_limit_ = time_limit;
  }

  friend auto operator==(const SearchBudget&, const SearchBudget&) noexcept -> bool = default;

private:
  std::optional<double> time_limit_;
};

/** Throws if an unbounded slot solver lacks both `time_limit` and a cancellation callback. */
inline void validate_stopping_condition(
    bool has_finite_limit,
    const SearchBudget& budget,
    bool has_callback,
    std::string_view parameter_label
) {
  if (!has_finite_limit && !budget.time_limit().has_value() && !has_callback) {
    throw invalid_argument(
        "{}=None requires SearchBudget.time_limit or a cancellation callback", parameter_label
    );
  }
}

}  // namespace cetp::slots
