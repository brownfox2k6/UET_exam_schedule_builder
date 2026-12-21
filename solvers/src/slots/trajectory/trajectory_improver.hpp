#pragma once

#include <cstdint>
#include <string_view>
#include <variant>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "slots/core/neighborhood.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/great_deluge/params.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"
#include "slots/trajectory/local_search/params.hpp"
#include "slots/trajectory/simulated_annealing/params.hpp"
#include "slots/trajectory/tabu_search/params.hpp"
#include "utils/random.hpp"

namespace cetp::slots {

using TrajectoryParams = std::variant<
    local_search::Params,
    tabu_search::Params,
    simulated_annealing::Params,
    late_acceptance::Params,
    great_deluge::Params>;

/** Throws if `params` lacks a finite limit, `budget.time_limit`, and a cancellation callback. */
void validate_stopping(
    const TrajectoryParams& params,
    const SearchBudget& budget,
    bool has_callback
);

/** Throws if `params` lacks a finite internal self-stopping limit. */
void validate_self_stopping(const TrajectoryParams& params, std::string_view context_label);

/** Validates `schedule`, runs the selected trajectory improver, and returns its `SlotResult`. */
[[nodiscard]] auto improve_slots(
    const ProblemData& problem,
    const Schedule& schedule,
    const TrajectoryParams& params,
    evaluation::Params evaluation_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

/**
 * Intensifies a pre-validated `SlotState` in place using caller-owned `sampler`, leaves `state`
 * at the best incumbent found, and returns whether `budget` expired.
 */
[[nodiscard]] auto improve_slots_in_place(
    SlotState& state,
    NeighborhoodSampler& sampler,
    const TrajectoryParams& params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED
) -> bool;

}  // namespace cetp::slots
