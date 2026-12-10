#pragma once

#include <cstdint>

#include "domain/problem_data.hpp"
#include "evaluation/params.hpp"
#include "slots/constructive/aco/params.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
#include "utils/random.hpp"

namespace cetp::slots::aco {

/** Reports progress after each one-based iteration and honors `budget` / cancellation. */
[[nodiscard]] auto solve(
    const ProblemData& problem,
    Params params,
    evaluation::Params evaluation_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

}  // namespace cetp::slots::aco
