#pragma once

#include <cstdint>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/trajectory/params.hpp"
#include "utils/random.hpp"

namespace cetp::slots {

/** Validates `schedule`, runs the selected trajectory improver, and returns its `SlotResult`. */
[[nodiscard]] auto improve_slots(
    const ProblemData& problem,
    ScheduleView schedule,
    const TrajectoryParams& params,
    evaluation::Params evaluation_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

}  // namespace cetp::slots
