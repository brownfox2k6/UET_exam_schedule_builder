#pragma once

#include <cstdint>
#include <functional>

#include "domain/problem_data.hpp"
#include "evaluation/params.hpp"
#include "slots/constructive/aco/params.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "utils/random.hpp"

namespace cetp::slots::aco {

/** Context passed to an optional pipeline-level intensifier on each iteration's best ant. */
struct IterationBestContext {
  uint64_t seed = DEFAULT_BASE_SEED;
  SearchBudget remaining_budget;
};

/**
 * Optional hook invoked on the iteration-best feasible `SlotState` before SMMAS pheromone update.
 * Returns `true` if the shared wall-clock budget expired during intensification.
 */
using IterationBestIntensifier = std::function<bool(SlotState&, const IterationBestContext&)>;

/** Reports progress after each one-based iteration and honors `budget` / cancellation. */
[[nodiscard]] auto solve(
    const ProblemData& problem,
    Params params,
    evaluation::Params evaluation_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {},
    const IterationBestIntensifier& intensifier = {}
) -> SlotResult;

}  // namespace cetp::slots::aco
