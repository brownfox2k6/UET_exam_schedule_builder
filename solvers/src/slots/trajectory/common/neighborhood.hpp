#pragma once

#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/common/move_probabilities.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/**
 * Search-scoped neighborhood sampler owning reusable transition and Kempe-chain scratch buffers
 * so sampling single moves, swaps, and Kempe chains performs zero hot-loop heap allocations.
 */
class NeighborhoodSampler {
public:
  explicit NeighborhoodSampler(const ProblemData& problem);
  ~NeighborhoodSampler() = default;
  NeighborhoodSampler(const NeighborhoodSampler&) = delete;
  auto operator=(const NeighborhoodSampler&) -> NeighborhoodSampler& = delete;
  NeighborhoodSampler(NeighborhoodSampler&&) noexcept = default;
  auto operator=(NeighborhoodSampler&&) noexcept -> NeighborhoodSampler& = default;

  /** Samples one random feasible neighborhood move according to `probabilities`. */
  [[nodiscard]] auto sample(
      const SlotState& state,
      const MoveProbabilities& probabilities,
      std::mt19937& random_engine
  ) -> std::optional<NeighborhoodMove>;

private:
  [[nodiscard]] auto sample_single_move(const SlotState& state, std::mt19937& random_engine)
      -> std::optional<NeighborhoodMove>;
  [[nodiscard]] auto sample_swap_move(const SlotState& state, std::mt19937& random_engine)
      -> std::optional<NeighborhoodMove>;
  [[nodiscard]] auto sample_kempe_move(const SlotState& state, std::mt19937& random_engine)
      -> std::optional<NeighborhoodMove>;

  Vector<ExamTransition> transitions_;
  MoveScratch move_scratch_;
};

}  // namespace cetp::slots
