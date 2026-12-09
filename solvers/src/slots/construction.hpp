#pragma once

#include <cstdint>
#include <optional>

#include "evaluation/params.hpp"
#include "problem_data.hpp"
#include "slots/param_validation.hpp"
#include "slots/search_budget.hpp"
#include "slots/slot_result.hpp"
#include "slots/slot_state.hpp"
#include "utils/random.hpp"

namespace cetp::slots {

/** Configuration for randomized DSATUR greedy schedule construction. */
class ConstructionParams {
public:
  [[nodiscard]] auto candidate_list_size() const noexcept -> int { return candidate_list_size_; }
  [[nodiscard]] auto max_retries() const noexcept -> std::optional<int> { return max_retries_; }

  void set_candidate_list_size(int candidate_list_size) {
    require_positive(candidate_list_size, "Construction.candidate_list_size");
    candidate_list_size_ = candidate_list_size;
  }

  void set_max_retries(std::optional<int> max_retries) {
    require_optional_positive(max_retries, "Construction.max_retries");
    max_retries_ = max_retries;
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  int candidate_list_size_ = 1;
  std::optional<int> max_retries_ = 100;
  // NOLINTEND(*-magic-numbers)
};

/** Returns the most constrained unscheduled exam or -1 for a complete schedule. */
[[nodiscard]] auto select_next_exam(const SlotState& state) -> int;

/** Standalone greedy constructive slot solver for benchmarking and initial solutions. */
[[nodiscard]] auto construct_slots(
    const ProblemData& problem,
    ConstructionParams params,
    evaluation::Params eval_params,
    SearchBudget budget = SearchBudget{},
    uint64_t base_seed = DEFAULT_BASE_SEED,
    const SlotProgressCallback& callback = {}
) -> SlotResult;

}  // namespace cetp::slots
