#pragma once

#include <cstdint>

#include "domain/problem_data.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/common/neighborhood.hpp"
#include "slots/trajectory/params.hpp"
#include "utils/random.hpp"

namespace cetp::slots {

/**
 * Reusable in-place trajectory intensifier owning a single `NeighborhoodSampler` scratch buffer.
 *
 * Callers such as memetic `AntColony` lazily construct one instance only when intensification is
 * enabled, keeping `SlotState` free of neighborhood scratch.
 */
class TrajectoryIntensifier {
public:
  explicit TrajectoryIntensifier(const ProblemData& problem)
      : sampler_(problem) {}
  ~TrajectoryIntensifier() = default;
  TrajectoryIntensifier(const TrajectoryIntensifier&) = delete;
  auto operator=(const TrajectoryIntensifier&) -> TrajectoryIntensifier& = delete;
  TrajectoryIntensifier(TrajectoryIntensifier&&) noexcept = default;
  auto operator=(TrajectoryIntensifier&&) noexcept -> TrajectoryIntensifier& = default;

  /**
   * Intensifies a pre-validated `SlotState` in place, leaves `state` at the best incumbent found,
   * and returns whether `budget` expired.
   */
  [[nodiscard]] auto intensify(
      SlotState& state,
      const TrajectoryParams& params,
      SearchBudget budget = SearchBudget{},
      uint64_t base_seed = DEFAULT_BASE_SEED
  ) -> bool;

private:
  NeighborhoodSampler sampler_;
};

}  // namespace cetp::slots
