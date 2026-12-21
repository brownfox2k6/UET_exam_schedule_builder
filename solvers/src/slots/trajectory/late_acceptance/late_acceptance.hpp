#pragma once

#include <random>

#include "slots/core/neighborhood.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"

namespace cetp::slots::late_acceptance {

inline constexpr PollingOptions POLLING_OPTIONS = DEFAULT_TRAJECTORY_POLLING;

/** Runs Late Acceptance Hill Climbing on `state` until limits or `search_run` budget expire. */
void run(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& search_run
);

}  // namespace cetp::slots::late_acceptance
