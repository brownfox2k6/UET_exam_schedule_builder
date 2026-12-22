#pragma once

#include "slots/trajectory/common/iteration_trajectory_params.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots::tabu_search {

/** Hyperparameters controlling Tabu Search neighborhood sampling and memory tenure. */
class Params : public IterationTrajectoryParams {
public:
  Params() noexcept
      : IterationTrajectoryParams("Tabu", DEFAULT_NUM_ITERATIONS, "Tabu.num_iterations") {}

  [[nodiscard]] auto min_tenure() const noexcept -> int { return min_tenure_; }
  [[nodiscard]] auto max_tenure() const noexcept -> int { return max_tenure_; }
  [[nodiscard]] auto candidate_list_size() const noexcept -> int { return candidate_list_size_; }

  void set_min_tenure(int min_tenure) { set_tenure_bounds(min_tenure, max_tenure_); }

  void set_max_tenure(int max_tenure) { set_tenure_bounds(min_tenure_, max_tenure); }

  void set_tenure_bounds(int min_tenure, int max_tenure) {
    require_non_negative_bounds(min_tenure, max_tenure, TENURE_BOUNDS);
    min_tenure_ = min_tenure;
    max_tenure_ = max_tenure;
  }

  void set_candidate_list_size(int candidate_list_size) {
    require_positive(candidate_list_size, "Tabu.candidate_list_size");
    candidate_list_size_ = candidate_list_size;
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  static constexpr BoundsConstraint TENURE_BOUNDS{
      .owner_label = "Tabu",
      .lower_name = "min_tenure",
      .upper_name = "max_tenure",
      .strict_upper = false,
  };

  // NOLINTBEGIN(*-magic-numbers)
  static constexpr int DEFAULT_NUM_ITERATIONS =
      500;                        // Number of Tabu Search iterations (nullopt = budget-only)
  int min_tenure_ = 7;            // Minimum tabu tenure in iterations
  int max_tenure_ = 15;           // Maximum tabu tenure in iterations
  int candidate_list_size_ = 64;  // Sampled candidates evaluated per iteration
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::tabu_search
