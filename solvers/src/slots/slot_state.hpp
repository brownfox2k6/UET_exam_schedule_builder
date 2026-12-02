#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <random>

#include "evaluation/slot_evaluator.hpp"
#include "problem_data.hpp"
#include "utils/available_set.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::slots {

/**
 * Mutable Stage-1 feasible schedule state used by slot-scheduling metaheuristics.
 *
 * Encapsulates student-conflict counts, per-exam conflict-free slots, unified Stage-1 capacity
 * loads (pool 0 = global, pools 1+ = restricted room subsets), exact incremental penalty, and
 * single/swap/Kempe-chain move operators.
 */
class SlotState {
public:
  explicit SlotState(const evaluation::SlotEvaluator& evaluator);
  ~SlotState();
  SlotState(const SlotState&) = delete;
  auto operator=(const SlotState&) -> SlotState& = delete;
  SlotState(SlotState&&) noexcept;
  auto operator=(SlotState&&) noexcept -> SlotState&;

  void reset();
  void load(const Vector<int>& schedule);

  void assign(int exam, int slot, double precomputed_delta);

  [[nodiscard]] auto problem() const noexcept -> const ProblemData& { return *problem_; }
  [[nodiscard]] auto evaluator() const noexcept -> const evaluation::SlotEvaluator& {
    return *evaluator_;
  }
  [[nodiscard]] auto assigned_slots() const noexcept -> const Vector<int>& {
    return assigned_slots_;
  }
  [[nodiscard]] auto assigned_slot(int exam) const noexcept -> int { return assigned_slots_[exam]; }
  [[nodiscard]] auto penalty() const noexcept -> double { return penalty_; }
  void sync_penalty(double exact_penalty) noexcept { penalty_ = exact_penalty; }

  [[nodiscard]] auto conflict_free_slots(int exam) const -> Span<const int> {
    return available_slots_by_exam_[exam];
  }
  [[nodiscard]] auto conflict_free_count(int exam) const -> int {
    return available_slots_by_exam_.get_available_count(exam);
  }
  [[nodiscard]] auto can_fit_capacity(int exam, int slot) const -> bool;
  [[nodiscard]] auto can_assign(int exam, int slot) const -> bool;
  [[nodiscard]] auto count_feasible_slots(int exam) const -> int;
  void collect_feasible_slots(int exam, Vector<int>& feasible_slots) const;
  [[nodiscard]] auto sample_random_conflict_free_slot(int exam, std::mt19937& random_engine) const
      -> int {
    return available_slots_by_exam_.get_random(exam, random_engine);
  }

  /** Penalty change of assigning or moving `exam` to `new_slot`. */
  [[nodiscard]] auto delta_penalty(int exam, int new_slot) const -> double;

  [[nodiscard]] auto can_move(int exam, int new_slot) const -> bool;
  void apply_move(int exam, int new_slot, double precomputed_delta);

  [[nodiscard]] auto can_swap(int exam_1, int exam_2) const -> bool;
  [[nodiscard]] auto delta_swap(int exam_1, int exam_2) const -> double;
  void apply_swap(int exam_1, int exam_2, double precomputed_delta);

  /** Evaluates the Kempe chain swapping `seed_exam` toward `target_slot` without applying it. */
  [[nodiscard]] auto delta_kempe_chain(int seed_exam, int target_slot) -> std::optional<double> {
    return prepare_kempe_chain(seed_exam, target_slot);
  }

  /**
   * Evaluates the Kempe chain swapping `seed_exam` toward `target_slot` and applies it iff
   * Stage-1 feasible and `accept(delta)` returns `true`.
   */
  template <typename AcceptPredicate>
  [[nodiscard]] auto try_kempe_chain(int seed_exam, int target_slot, const AcceptPredicate& accept)
      -> bool {
    const std::optional<double> delta = prepare_kempe_chain(seed_exam, target_slot);
    if (!delta.has_value() || !accept(*delta)) {
      return false;
    }
    commit_kempe_chain(*delta);
    return true;
  }

private:
  struct KempeScratch {
    // NOLINTBEGIN(*-non-private-*)
    Vector<uint8_t> in_chain;
    Vector<int> exams;
    Vector<int> destination_slots;
    Vector<SlotLoad> pool_deltas;
    Vector<uint8_t> pool_touched;
    Vector<int> touched_pools;
    // NOLINTEND(*-non-private-*)

    explicit KempeScratch(const ProblemData& problem);
  };

  void place_exam(int exam, int slot);
  void remove_exam(int exam);
  void record_penalty_delta(double delta);
  [[nodiscard]] auto fits_load_delta(int slot, int pool, SlotLoad delta) const -> bool {
    return problem_->pool_limits[pool].accepts(slot_loads_[slot, pool] + delta);
  }
  [[nodiscard]] auto can_swap_capacity(int exam_1, int exam_2) const -> bool;
  [[nodiscard]] auto build_kempe_chain(int seed_exam, int target_slot) -> bool;
  [[nodiscard]] auto prepare_kempe_chain(int seed_exam, int target_slot) -> std::optional<double>;
  void commit_kempe_chain(double delta);

  const ProblemData* problem_ = nullptr;
  const evaluation::SlotEvaluator* evaluator_ = nullptr;

  Matrix<int> conflicting_exams_count_;
  Vector<int> assigned_slots_;
  AvailableSet available_slots_by_exam_;
  Matrix<SlotLoad> slot_loads_;

  // NOLINTNEXTLINE(*-magic-numbers)
  static constexpr int RECOMPUTE_PENALTY_MASK = 4095;

  double penalty_ = 0.0;
  int mutation_count_ = 0;
  std::unique_ptr<KempeScratch> kempe_scratch_;
};

}  // namespace cetp::slots
