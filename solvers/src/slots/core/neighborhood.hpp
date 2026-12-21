#pragma once

#include <cstdint>
#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "slots/core/move_probabilities.hpp"
#include "slots/core/slot_state.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/**
 * Search-scoped neighborhood sampler owning reusable transition and Kempe-chain scratch buffers
 * so sampling single moves, swaps, and Kempe chains performs zero hot-loop heap allocations.
 */
class NeighborhoodSampler {
public:
  explicit NeighborhoodSampler(const ProblemData& problem);

  /** Samples one random feasible neighborhood move according to `probabilities`. */
  [[nodiscard]] auto sample(
      const SlotState& state,
      const MoveProbabilities& probabilities,
      std::mt19937& random_engine
  ) -> std::optional<NeighborhoodMove>;

private:
  [[nodiscard]] static auto can_swap_capacity(const SlotState& state, ExamId exam_1, ExamId exam_2)
      -> bool;
  [[nodiscard]] static auto can_swap(const SlotState& state, ExamId exam_1, ExamId exam_2) -> bool;

  [[nodiscard]] auto sample_single_move(const SlotState& state, std::mt19937& random_engine)
      -> std::optional<NeighborhoodMove>;
  [[nodiscard]] auto sample_swap_move(const SlotState& state, std::mt19937& random_engine)
      -> std::optional<NeighborhoodMove>;
  [[nodiscard]] auto sample_kempe_move(const SlotState& state, std::mt19937& random_engine)
      -> std::optional<NeighborhoodMove>;
  [[nodiscard]] auto build_kempe_chain(const SlotState& state, ExamId seed_exam, SlotId target_slot)
      -> bool;

  Vector<ExamTransition> transitions_;
  Vector<uint8_t> in_chain_;
  Vector<ExamId> kempe_exams_;
  Vector<SlotId> kempe_destination_slots_;
  Vector<int> pool_delta_index_;
  Vector<evaluation::PoolLoadDelta> touched_pool_deltas_;
};

}  // namespace cetp::slots
