#pragma once

#include <random>

#include "slots/core/neighborhood.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/great_deluge/params.hpp"

namespace cetp::slots::great_deluge {

inline constexpr PollingOptions POLLING_OPTIONS = DEFAULT_TRAJECTORY_POLLING;

/** Runs Great Deluge on `state` until limits or `search_run` budget expire. */
void run(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& search_run
);

}  // namespace cetp::slots::great_deluge
