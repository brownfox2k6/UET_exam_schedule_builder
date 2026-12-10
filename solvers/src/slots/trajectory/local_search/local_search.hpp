#pragma once

#include <cstdint>

#include "domain/problem_data.hpp"
#include "evaluation/params.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/trajectory/local_search/params.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::local_search {

/** Validates the initial schedule and improves it according to the evaluation parameters. */
[[nodiscard]] auto improve(
    const ProblemData& problem,
    const Vector<int>& schedule,
    Params params,
    evaluation::Params evaluation_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

}  // namespace cetp::slots::local_search
