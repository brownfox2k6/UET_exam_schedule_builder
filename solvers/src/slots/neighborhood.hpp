#pragma once

#include <cstdint>
#include <optional>
#include <random>

#include "slots/move_probabilities.hpp"
#include "slots/slot_state.hpp"

namespace cetp::slots {

/** Neighborhood move operator kind used by trajectory slot improvers. */
enum class MoveKind : uint8_t {
  SINGLE_MOVE,
  SWAP,
  KEMPE_CHAIN,
};

/** Feasible neighborhood move proposal paired with its exact objective `delta`. */
struct NeighborhoodMove {
  // NOLINTBEGIN(*-non-private-*)
  MoveKind kind = MoveKind::SINGLE_MOVE;
  int exam_1 = -1;
  int exam_2 = -1;
  int target_slot = -1;
  double delta = 0.0;
  // NOLINTEND(*-non-private-*)
};

/**
 * Samples one random feasible neighborhood move according to `probabilities`.
 *
 * When the returned move has `kind == MoveKind::KEMPE_CHAIN`, `state` retains the prepared chain
 * so the caller may immediately commit it with `apply_neighborhood_move` or snapshot it via
 * `SlotState::copy_prepared_kempe_chain` without repeating BFS.
 */
[[nodiscard]] auto sample_neighborhood_move(
    SlotState& state,
    const MoveProbabilities& probabilities,
    std::mt19937& random_engine
) -> std::optional<NeighborhoodMove>;

/** Controls Kempe-first perturbation bursts used by trajectory restarts and diversification. */
struct PerturbationOptions {
  // NOLINTBEGIN(*-non-private-*)
  int target_moves = 0;
  int max_attempts = 0;
  // NOLINTEND(*-non-private-*)
};

/** Commits a sampled `move` onto `state`; `KEMPE_CHAIN` requires the matching prepared chain. */
void apply_neighborhood_move(SlotState& state, const NeighborhoodMove& move);

/**
 * Applies up to `options.target_moves` random feasible moves to escape a local optimum,
 * preferring Kempe-chain moves during the first half of attempts when enabled in `probabilities`.
 */
void perturb_state(
    SlotState& state,
    const MoveProbabilities& probabilities,
    PerturbationOptions options,
    std::mt19937& random_engine
);

}  // namespace cetp::slots
