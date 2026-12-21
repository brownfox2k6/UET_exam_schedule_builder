#pragma once

#include <random>

#include "slots/core/neighborhood.hpp"
#include "slots/core/search_run.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/tabu_search/params.hpp"

namespace cetp::slots::tabu_search {

inline constexpr int TABU_CALLBACK_POLL_MASK = 63;

inline constexpr PollingOptions POLLING_OPTIONS{
    .clock_check_mask = 0,
    .callback_poll_mask = TABU_CALLBACK_POLL_MASK,
};

/** Runs candidate-list Tabu Search on `state` until limits or `search_run` budget expire. */
void run(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    std::mt19937& random_engine,
    SearchRun& search_run
);

}  // namespace cetp::slots::tabu_search
