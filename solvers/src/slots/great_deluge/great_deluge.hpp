#pragma once

#include <cstdint>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/great_deluge/params.hpp"
#include "slots/search_budget.hpp"
#include "slots/slot_result.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::great_deluge {

/** Validates the initial schedule and improves it using Great Deluge / Flex-Deluge. */
[[nodiscard]] auto improve(
    const ProblemData& problem,
    const Vector<int>& schedule,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

}  // namespace cetp::slots::great_deluge
