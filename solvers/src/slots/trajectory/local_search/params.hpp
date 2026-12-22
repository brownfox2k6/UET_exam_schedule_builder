#pragma once

#include <optional>
#include <string_view>

#include "slots/core/search_budget.hpp"
#include "slots/trajectory/common/move_probabilities.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots::local_search {

class Params : public TrajectoryMoveParams {
public:
  Params() noexcept
      : TrajectoryMoveParams("LS") {}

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

  [[nodiscard]] auto has_finite_stopping_limit() const noexcept -> bool {
    const bool may_search = !max_improvements_.has_value() || *max_improvements_ > 0;
    return patience_.has_value() || !may_search;
  }

  [[nodiscard]] static auto stopping_parameter_label() noexcept -> std::string_view {
    return "LS.patience";
  }

  void validate_stopping(const SearchBudget& budget, bool has_callback) const {
    validate_stopping_condition(
        has_finite_stopping_limit(), budget, has_callback, stopping_parameter_label()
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
