#pragma once

#include <cstdint>
#include <optional>
#include <random>

#include "domain/problem_data.hpp"
#include "slots/core/move_probabilities.hpp"
#include "slots/core/slot_state.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/**
 * Feasible neighborhood move proposal backed by a `NeighborhoodSampler`'s reusable buffer.
 *
 * `transitions` remains valid until the next `NeighborhoodSampler::sample` call on the
 * same sampler; callers that retain a move across samples must copy its transitions into
 * their own reusable storage.
 */
struct NeighborhoodMove {
  Span<const ExamTransition> transitions;
  double delta = 0.0;
};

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
  [[nodiscard]] auto sample_single_move(const SlotState& state, std::mt19937& random_engine)
      -> std::optional<NeighborhoodMove>;
  [[nodiscard]] auto sample_swap_move(const SlotState& state, std::mt19937& random_engine)
      -> std::optional<NeighborhoodMove>;
  [[nodiscard]] auto sample_kempe_move(const SlotState& state, std::mt19937& random_engine)
      -> std::optional<NeighborhoodMove>;
  [[nodiscard]] auto build_kempe_chain(const SlotState& state, int seed_exam, int target_slot)
      -> bool;

  Vector<ExamTransition> transitions_;
  Vector<uint8_t> in_chain_;
  Vector<int> kempe_exams_;
  Vector<int> kempe_destination_slots_;
  Vector<SlotLoad> pool_deltas_;
  Vector<uint8_t> pool_touched_;
  Vector<int> touched_pools_;
};

/** Commits a sampled `move` onto `state`. */
void apply_neighborhood_move(SlotState& state, const NeighborhoodMove& move);

}  // namespace cetp::slots
