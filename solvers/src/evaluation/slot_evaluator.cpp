#include "evaluation/slot_evaluator.hpp"

#include <cassert>
#include <cmath>
#include <optional>

#include "domain/problem_data.hpp"
#include "domain/room_pool.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "utils/enumerate.hpp"
#include "utils/jagged_array.hpp"
#include "utils/limits.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::evaluation {
namespace {

constexpr double SECONDS_PER_DAY = 86400.0;

// Exponential decay by day gap:
//   Unbounded: exp(-log(base) * seconds / SECONDS_PER_DAY) = base ^ (-days)
//   Hard cutoff (when max_penalty_days = D):
//     base ^ (-days)   for days < D
//     0.0              for days >= D
auto build_proximity_penalties(const ProblemData& problem, const Params& params) -> Matrix<double> {
  const int num_slots = problem.slots.count();
  const Vector<Timestamp>& timestamps = problem.slots.timestamps;
  const double log_decay_rate = -std::log(params.penalty_decay_base()) / SECONDS_PER_DAY;
  const double max_gap_seconds = params.max_penalty_days().value_or(INF) * SECONDS_PER_DAY;

  Matrix<double> penalties(num_slots, num_slots, INF);
  for (SlotId slot_1 = 0; slot_1 < num_slots; ++slot_1) {
    for (SlotId slot_2 = slot_1 + 1; slot_2 < num_slots; ++slot_2) {
      const auto gap_seconds = double(timestamps[slot_2] - timestamps[slot_1]);
      const double penalty =
          gap_seconds >= max_gap_seconds ? 0.0 : std::exp(log_decay_rate * gap_seconds);
      penalties[slot_1, slot_2] = penalty;
      penalties[slot_2, slot_1] = penalty;
    }
  }
  return penalties;
}

auto build_conflict_weights(const ProblemData& problem) -> JaggedArray<double> {
  JaggedArray<double> weights;
  weights.reserve_num_rows(problem.exams.count());
  weights.reserve_num_elements(problem.conflicts.directed_edge_count());
  for (ExamId exam : problem.exams.ids()) {
    const auto exam_credits = double(problem.exams.credits[exam]);
    const Span<const ExamId> conflict_exams = problem.conflicts.neighbors(exam);
    const Span<const int> shared_counts = problem.conflicts.shared_students(exam);
    for (const auto [neighbor_index, neighbor_exam] : enumerate(conflict_exams)) {
      const auto neighbor_credits = double(problem.exams.credits[neighbor_exam]);
      weights.append(double(shared_counts[neighbor_index]) * (exam_credits + neighbor_credits));
    }
    weights.finish_row();
  }
  return weights;
}

}  // namespace

auto SlotEvaluator::build_pool_load_curves(const ProblemData& problem, const Params& params)
    -> Vector<PoolLoadPenaltyCurve> {
  Vector<PoolLoadPenaltyCurve> curves;
  if (params.high_load_penalty_weight() <= 0.0) {
    return curves;
  }
  const double threshold = params.high_load_threshold();
  const double inverse_headroom = 1.0 / (1.0 - threshold);
  curves.reserve(problem.room_pools.count());
  for (PoolId pool : problem.room_pools.ids()) {
    const CapacityLimit limit = problem.room_pools.limits[pool];
    PoolLoadPenaltyCurve curve;
    if (limit.rooms > 0) {
      const auto rooms = double(limit.rooms);
      curve.room_threshold = threshold * rooms;
      curve.room_scale = inverse_headroom / rooms;
    }
    if (limit.seats > 0) {
      const auto seats = double(limit.seats);
      curve.seat_threshold = threshold * seats;
      curve.seat_scale = inverse_headroom / seats;
    }
    curves.push_back(curve);
  }
  return curves;
}

SlotEvaluator::SlotEvaluator(const ProblemData& problem, const Params& params)
    : problem_(&problem),
      proximity_penalties_(build_proximity_penalties(problem, params)),
      conflict_weights_(build_conflict_weights(problem)),
      high_load_penalty_weight_(params.high_load_penalty_weight()),
      pool_load_curves_(build_pool_load_curves(problem, params)) {}

void SlotEvaluator::accumulate_proximity_deltas(
    ExamId exam,
    SlotId assigned_slot,
    ScheduleView schedule,
    Matrix<double>& proximity_deltas
) const noexcept {
  assert(schedule.size() == problem_->exams.count());
  assert(proximity_deltas.num_rows() == problem_->exams.count());
  assert(proximity_deltas.num_cols() == problem_->slots.count());

  const Span<const double> decay_row = proximity_penalties_.row(assigned_slot);
  const Span<const ExamId> conflict_exams = problem_->conflicts.neighbors(exam);
  const Span<const double> weights = conflict_weights_[exam];

  for (const auto [neighbor_index, neighbor_exam] : enumerate(conflict_exams)) {
    if (schedule[neighbor_exam] != UNASSIGNED_SLOT) {
      continue;
    }
    const double weight = weights[neighbor_index];
    Span<double> destination = proximity_deltas.row(neighbor_exam);

    // `decay_row[assigned_slot]` is `INF`; save and restore it to keep one vectorizable loop.
    const double saved = destination[assigned_slot];
    for (SlotId slot : problem_->slots.ids()) {
      destination[slot] += weight * decay_row[slot];
    }
    destination[assigned_slot] = saved;
  }
}

auto SlotEvaluator::pool_load_penalty(PoolId pool, SlotLoad load) const noexcept -> double {
  if (high_load_penalty_weight_ <= 0.0) {
    return 0.0;
  }
  const auto squared_excess = [](double usage, double threshold, double scale) noexcept -> double {
    if (usage <= threshold) {
      return 0.0;
    }
    const double excess = (usage - threshold) * scale;
    return excess * excess;
  };
  const PoolLoadPenaltyCurve& curve = pool_load_curves_[pool];
  const double room_excess =
      squared_excess(double(load.min_rooms), curve.room_threshold, curve.room_scale);
  const double seat_excess =
      squared_excess(double(load.min_seats), curve.seat_threshold, curve.seat_scale);
  return high_load_penalty_weight_ * (room_excess + seat_excess);
}

auto SlotEvaluator::pool_load_penalty_delta(
    const Matrix<SlotLoad>& slot_loads,
    SlotId slot,
    PoolId pool,
    SlotLoad delta
) const noexcept -> double {
  const SlotLoad current = slot_loads[slot, pool];
  return pool_load_penalty(pool, current + delta) - pool_load_penalty(pool, current);
}

auto SlotEvaluator::evaluate_proximity_penalty(ScheduleView schedule) const noexcept -> double {
  assert(schedule.size() == problem_->exams.count());
  double total = 0.0;
  for (ExamId exam : problem_->exams.ids()) {
    const SlotId slot = schedule[exam];
    if (slot == UNASSIGNED_SLOT) {
      continue;
    }
    const Span<const ExamId> conflict_exams = problem_->conflicts.neighbors(exam);
    const Span<const double> weights = conflict_weights_[exam];
    for (const auto [neighbor_index, neighbor_exam] : enumerate(conflict_exams)) {
      if (neighbor_exam <= exam) {
        continue;
      }
      const SlotId neighbor_slot = schedule[neighbor_exam];
      if (neighbor_slot == UNASSIGNED_SLOT || neighbor_slot == slot) {
        continue;
      }
      total += weights[neighbor_index] * proximity_penalties_[slot, neighbor_slot];
    }
  }
  return total;
}

auto SlotEvaluator::evaluate_high_load_penalty(const Matrix<SlotLoad>& slot_loads) const noexcept
    -> double {
  double total = 0.0;
  for (SlotId slot : problem_->slots.ids()) {
    for (PoolId pool : problem_->room_pools.ids()) {
      total += pool_load_penalty(pool, slot_loads[slot, pool]);
    }
  }
  return total;
}

auto SlotEvaluator::evaluate_schedule_breakdown(SlotScheduleStateView state) const noexcept
    -> PenaltyBreakdown {
  assert(state.slot_loads != nullptr);
  PenaltyBreakdown breakdown;
  breakdown.proximity_penalty = evaluate_proximity_penalty(state.schedule);
  if (has_high_load_penalty()) {
    breakdown.high_load_penalty = evaluate_high_load_penalty(*state.slot_loads);
  }
  return breakdown;
}

auto SlotEvaluator::evaluate_schedule(SlotScheduleStateView state) const noexcept -> double {
  return evaluate_schedule_breakdown(state).total();
}

auto SlotEvaluator::delta_proximity_move(
    ScheduleView schedule,
    SingleMoveQuery query
) const noexcept -> double {
  const SlotId current_slot = schedule[query.exam];
  if (query.new_slot == current_slot) {
    return 0.0;
  }

  const Span<const ExamId> conflict_exams = problem_->conflicts.neighbors(query.exam);
  const Span<const double> weights = conflict_weights_[query.exam];
  const Span<const double> new_row = proximity_penalties_.row(query.new_slot);
  const Span<const double> old_row = current_slot != UNASSIGNED_SLOT
                                         ? proximity_penalties_.row(current_slot)
                                         : Span<const double>{};
  double delta = 0.0;

  for (const auto [neighbor_index, neighbor_exam] : enumerate(conflict_exams)) {
    if (neighbor_exam == query.ignore_exam) {
      continue;
    }
    const SlotId neighbor_slot = schedule[neighbor_exam];
    if (neighbor_slot == UNASSIGNED_SLOT) {
      continue;
    }
    assert(neighbor_slot != query.new_slot);
    double penalty_difference = new_row[neighbor_slot];
    if (current_slot != UNASSIGNED_SLOT) {
      assert(neighbor_slot != current_slot);
      penalty_difference -= old_row[neighbor_slot];
    }
    delta += weights[neighbor_index] * penalty_difference;
  }
  return delta;
}

auto SlotEvaluator::delta_high_load_move(
    SlotScheduleStateView state,
    ExamId exam,
    SlotId new_slot
) const noexcept -> double {
  assert(state.slot_loads != nullptr);
  if (!has_high_load_penalty()) {
    return 0.0;
  }
  const SlotId current_slot = state.schedule[exam];
  if (new_slot == current_slot) {
    return 0.0;
  }
  double delta = 0.0;
  for (const PoolDemand& demand : problem_->exams.pool_demands[exam]) {
    delta += pool_load_penalty_delta(*state.slot_loads, new_slot, demand.pool, demand.load);
    if (current_slot != UNASSIGNED_SLOT) {
      delta += pool_load_penalty_delta(*state.slot_loads, current_slot, demand.pool, -demand.load);
    }
  }
  return delta;
}

auto SlotEvaluator::delta_move(
    SlotScheduleStateView state,
    ExamId exam,
    SlotId new_slot
) const noexcept -> double {
  assert(state.slot_loads != nullptr);
  if (new_slot == state.schedule[exam]) {
    return 0.0;
  }
  return delta_proximity_move(
             state.schedule, {.exam = exam, .new_slot = new_slot, .ignore_exam = INVALID_EXAM}
         )
         + delta_high_load_move(state, exam, new_slot);
}

auto SlotEvaluator::delta_two_slot_high_load(
    const Matrix<SlotLoad>& slot_loads,
    SlotId positive_slot,
    SlotId negative_slot,
    Span<const PoolLoadDelta> pool_deltas
) const noexcept -> double {
  if (!has_high_load_penalty()) {
    return 0.0;
  }
  double delta = 0.0;
  for (const PoolLoadDelta& entry : pool_deltas) {
    delta += pool_load_penalty_delta(slot_loads, positive_slot, entry.pool, entry.delta);
    delta += pool_load_penalty_delta(slot_loads, negative_slot, entry.pool, -entry.delta);
  }
  return delta;
}

auto SlotEvaluator::delta_swap(
    SlotScheduleStateView state,
    ExamId exam_1,
    ExamId exam_2,
    Span<const PoolLoadDelta> pool_deltas
) const noexcept -> double {
  assert(state.slot_loads != nullptr);
  const SlotId slot_1 = state.schedule[exam_1];
  const SlotId slot_2 = state.schedule[exam_2];
  assert(slot_1 >= 0 && slot_2 >= 0);
  if (slot_1 == slot_2) {
    return 0.0;
  }

  // Ignore the partner exam on both sides: their mutual time distance is symmetric and unchanged.
  const double delta =
      delta_proximity_move(
          state.schedule, {.exam = exam_1, .new_slot = slot_2, .ignore_exam = exam_2}
      )
      + delta_proximity_move(
          state.schedule, {.exam = exam_2, .new_slot = slot_1, .ignore_exam = exam_1}
      );
  return delta + delta_two_slot_high_load(*state.slot_loads, slot_1, slot_2, pool_deltas);
}

auto SlotEvaluator::delta_symmetric_reassignment(
    SlotScheduleStateView state,
    SymmetricReassignment reassignment
) const noexcept -> double {
  assert(state.slot_loads != nullptr);
  assert(reassignment.exams.size() == reassignment.new_slots.size());
  if (reassignment.exams.empty()) {
    return 0.0;
  }
  assert(reassignment.source_slot != UNASSIGNED_SLOT);
  assert(reassignment.target_slot != UNASSIGNED_SLOT);
  assert(reassignment.source_slot != reassignment.target_slot);
  const Span<const double> source_row = proximity_penalties_.row(reassignment.source_slot);
  const Span<const double> target_row = proximity_penalties_.row(reassignment.target_slot);
  double delta = 0.0;
  for (const auto [index, exam] : enumerate(reassignment.exams)) {
    const SlotId old_slot = state.schedule[exam];
    [[maybe_unused]] const SlotId new_slot = reassignment.new_slots[index];
    assert(
        (old_slot == reassignment.source_slot && new_slot == reassignment.target_slot)
        || (old_slot == reassignment.target_slot && new_slot == reassignment.source_slot)
    );
    const bool is_moving_to_target = old_slot == reassignment.source_slot;
    const Span<const double> old_row = is_moving_to_target ? source_row : target_row;
    const Span<const double> new_row = is_moving_to_target ? target_row : source_row;
    const Span<const ExamId> conflict_exams = problem_->conflicts.neighbors(exam);
    const Span<const double> weights = conflict_weights_[exam];

    for (const auto [neighbor_index, neighbor_exam] : enumerate(conflict_exams)) {
      if (reassignment.is_in_subset[neighbor_exam] != 0) {
        continue;
      }
      const SlotId neighbor_slot = state.schedule[neighbor_exam];
      if (neighbor_slot == UNASSIGNED_SLOT) {
        continue;
      }
      assert(neighbor_slot != new_slot);
      assert(neighbor_slot != old_slot);
      delta += weights[neighbor_index] * (new_row[neighbor_slot] - old_row[neighbor_slot]);
    }
  }
  return delta
         + delta_two_slot_high_load(
             *state.slot_loads,
             reassignment.target_slot,
             reassignment.source_slot,
             reassignment.pool_deltas
         );
}

}  // namespace cetp::evaluation
