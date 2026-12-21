#pragma once

#include <random>

#include "slots/core/neighborhood.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/local_search/params.hpp"

namespace cetp::slots::local_search {

inline constexpr PollingOptions POLLING_OPTIONS = DEFAULT_TRAJECTORY_POLLING;

/** Runs stochastic downhill local search on `state` until limits or `search_run` budget expire. */
void run(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& search_run
);

}  // namespace cetp::slots::local_search
