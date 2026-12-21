#pragma once

#include <random>

#include "slots/core/neighborhood.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/simulated_annealing/params.hpp"

namespace cetp::slots::simulated_annealing {

inline constexpr PollingOptions POLLING_OPTIONS = DEFAULT_TRAJECTORY_POLLING;

/** Runs geometric-cooling Simulated Annealing on `state` until limits or budget expire. */
void run(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& search_run
);

}  // namespace cetp::slots::simulated_annealing
