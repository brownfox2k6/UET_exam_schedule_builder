#pragma once

#include <cstdint>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/simulated_annealing/params.hpp"
#include "utils/random.hpp"

namespace cetp::slots::simulated_annealing {

/** Validates the initial schedule and improves it using geometric-cooling Simulated Annealing. */
[[nodiscard]] auto improve(
    const ProblemData& problem,
    const Schedule& schedule,
    Params params,
    evaluation::Params evaluation_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

/** Intensifies a pre-validated `SlotState` in place, leaving it at the best incumbent found. */
[[nodiscard]] auto improve_in_place(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const Params& params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED
) -> bool;

}  // namespace cetp::slots::simulated_annealing
