#pragma once

#include <optional>

#include "slots/core/move_probabilities.hpp"
#include "slots/core/search_budget.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots::local_search {

class Params : public TrajectoryMoveParams {
public:
  // NOLINTBEGIN(*-magic-numbers)
  Params() noexcept
      : TrajectoryMoveParams(
            "LS",
            {.weight_1_move = 0.5, .weight_2_swap = 0.5, .weight_kempe = 0.0}
        ) {}
  // NOLINTEND(*-magic-numbers)

  [[nodiscard]] auto max_improvements() const noexcept -> std::optional<int> {
    return max_improvements_;
  }
  [[nodiscard]] auto patience() const noexcept -> std::optional<int> { return patience_; }

  void set_max_improvements(std::optional<int> max_improvements) {
    require_optional_non_negative(max_improvements, "LS.max_improvements");
    max_improvements_ = max_improvements;
  }

  void set_patience(std::optional<int> patience) {
    require_optional_non_negative(patience, "LS.patience");
    patience_ = patience;
  }

  void validate_stopping(const SearchBudget& budget, bool has_callback) const {
    const bool may_search = !max_improvements_.has_value() || *max_improvements_ > 0;
    validate_stopping_condition(
        patience_.has_value() || !may_search, budget, has_callback, "LS.patience"
    );
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> max_improvements_ = 10;  // Max successful downhill moves (nullopt = unbounded)
  std::optional<int> patience_ = 100;         // Max non-improving stochastic steps
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::local_search
