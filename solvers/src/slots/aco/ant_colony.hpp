#pragma once

#include <cstdint>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/aco/params.hpp"
#include "slots/search_budget.hpp"
#include "slots/slot_result.hpp"
#include "utils/random.hpp"

namespace cetp::slots::aco {

/** Reports progress after each one-based iteration and honors `budget` / cancellation. */
[[nodiscard]] auto solve(
    const ProblemData& problem,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

}  // namespace cetp::slots::aco
