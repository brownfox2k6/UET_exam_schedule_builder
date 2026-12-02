#pragma once

#include <cstdint>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/search_budget.hpp"
#include "slots/slot_result.hpp"
#include "slots/tabu_search/params.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::tabu_search {

/** Solves the Stage-1 exam slot scheduling problem using Tabu Search. */
[[nodiscard]] auto solve(
    const ProblemData& problem,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

/** Validates the initial schedule and improves it using Tabu Search. */
[[nodiscard]] auto improve(
    const ProblemData& problem,
    const Vector<int>& schedule,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

}  // namespace cetp::slots::tabu_search
