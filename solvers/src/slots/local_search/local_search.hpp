#pragma once

#include <cstdint>
#include <random>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/local_search/params.hpp"
#include "slots/search_budget.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::slots::local_search {

/** Summary statistics from an in-place local-search pass. */
struct ImproveStats {
  // NOLINTBEGIN(*-non-private-*)
  int iterations = 0;
  int improvements = 0;
  bool stopped_early = false;
  // NOLINTEND(*-non-private-*)
};

/**
 * Internal seam: improves `state` in place without reallocating evaluation tables or state.
 * Shared by hybrid metaheuristics (e.g. Memetic / ILS) without leaking outer search history.
 */
auto improve_in_place(
    SlotState& state,
    const Params& params,
    std::mt19937& random_engine,
    const SearchClock* clock = nullptr
) -> ImproveStats;

/** Validates the initial schedule and improves it according to the evaluation parameters. */
[[nodiscard]] auto improve(
    const ProblemData& problem,
    const Vector<int>& schedule,
    Params params,
    evaluation::Params eval_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

}  // namespace cetp::slots::local_search
