#pragma once

#include <cstdint>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "slots/constructive/dsatur/params.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "utils/random.hpp"

namespace cetp::slots {

/** Returns the most constrained unscheduled exam or `INVALID_EXAM` for a complete schedule. */
[[nodiscard]] auto select_next_exam(const SlotState& state) -> ExamId;

/** Standalone greedy constructive slot solver for benchmarking and initial solutions. */
[[nodiscard]] auto construct_slots(
    const ProblemData& problem,
    ConstructionParams params,
    evaluation::Params evaluation_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

}  // namespace cetp::slots
