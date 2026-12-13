#pragma once

#include <optional>

#include "slots/core/search_budget.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots {

/** Configuration for randomized DSATUR greedy schedule construction. */
class ConstructionParams {
public:
  [[nodiscard]] auto candidate_list_size() const noexcept -> int { return candidate_list_size_; }
  [[nodiscard]] auto max_retries() const noexcept -> std::optional<int> { return max_retries_; }

  void set_candidate_list_size(int candidate_list_size) {
    require_positive(candidate_list_size, "Construction.candidate_list_size");
    candidate_list_size_ = candidate_list_size;
  }

  void set_max_retries(std::optional<int> max_retries) {
    require_optional_positive(max_retries, "Construction.max_retries");
    max_retries_ = max_retries;
  }

  void validate_stopping(const SearchBudget& budget, bool has_callback) const {
    validate_stopping_condition(
        max_retries_.has_value(), budget, has_callback, "Construction.max_retries"
    );
  }

  friend auto operator==(const ConstructionParams&, const ConstructionParams&) noexcept
      -> bool = default;

private:
  // NOLINTBEGIN(*-magic-numbers)
  int candidate_list_size_ = 1;
  std::optional<int> max_retries_ = 100;
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots
