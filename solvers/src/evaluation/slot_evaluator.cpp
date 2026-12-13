#include "evaluation/slot_evaluator.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

#include "domain/problem_data.hpp"
#include "domain/schedule_validation.hpp"
#include "evaluation/params.hpp"
#include "utils/exception.hpp"
#include "utils/jagged_array.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp::evaluation {
namespace {

constexpr double SECONDS_PER_DAY = 86400.0;

auto timestamp_distance(int64_t timestamp_1, int64_t timestamp_2) -> uint64_t {
  return timestamp_1 >= timestamp_2 ? uint64_t(timestamp_1) - uint64_t(timestamp_2)
                                    : uint64_t(timestamp_2) - uint64_t(timestamp_1);
}

// Exponential decay by day gap:
//   Unbounded: exp(-log(base) * seconds / SECONDS_PER_DAY) = base ^ (-days)
//   Clamped (when max_penalty_days = D):
//     base ^ (-days) - base ^ (-D)   for days < D
//     0.0                            for days >= D
auto build_proximity_penalties(const ProblemData& problem, const Params& params) -> Matrix<double> {
  const int num_slots = problem.num_slots;
  const Vector<int64_t>& timestamps = problem.slot_timestamps;
  const double decay_base = params.penalty_decay_base();
  const double log_decay_rate = -std::log(decay_base) / SECONDS_PER_DAY;
  const std::optional<double> max_penalty_days = params.max_penalty_days();
  const double max_gap_seconds =
      max_penalty_days.has_value() ? *max_penalty_days * SECONDS_PER_DAY : INFINITY;
  const double cutoff_floor =
      max_penalty_days.has_value() ? std::exp(log_decay_rate * max_gap_seconds) : 0.0;

  Matrix<double> penalties(num_slots, num_slots, INFINITY);
  for (int slot_1 = 0; slot_1 < num_slots; ++slot_1) {
    const int64_t timestamp_1 = timestamps[slot_1];
    for (int slot_2 = slot_1 + 1; slot_2 < num_slots; ++slot_2) {
      const int64_t timestamp_2 = timestamps[slot_2];
      const auto gap_seconds = double(timestamp_distance(timestamp_1, timestamp_2));
      const double penalty = gap_seconds >= max_gap_seconds
                                 ? 0.0
                                 : std::exp(log_decay_rate * gap_seconds) - cutoff_floor;
      penalties[slot_1, slot_2] = penalty;
      penalties[slot_2, slot_1] = penalty;
    }
  }
  return penalties;
}

auto build_conflict_weights(const ProblemData& problem) -> JaggedArray<double> {
  Vector<double> weights;
  weights.reserve(problem.conflicts_csr.num_elements());
  for (int exam : problem.exams()) {
    const auto exam_credits = double(problem.exam_credits[exam]);
    const auto [conflict_exams, shared_counts] = problem.conflicts_csr[exam];
    for (int neighbor_index = 0; neighbor_index < shared_counts.size(); ++neighbor_index) {
      const int neighbor = conflict_exams[neighbor_index];
      const auto neighbor_credits = double(problem.exam_credits[neighbor]);
      weights.push_back(double(shared_counts[neighbor_index]) * (exam_credits + neighbor_credits));
    }
  }
  Vector<int> offsets = problem.conflicts_csr.offsets();
  return {std::move(weights), std::move(offsets)};
}

auto build_slot_loads(const ProblemData& problem, Span<const int> schedule) -> Matrix<SlotLoad> {
  Matrix<SlotLoad> slot_loads(problem.num_slots, problem.num_room_pools, SlotLoad{});
  for (int exam : problem.exams()) {
    const int slot = schedule[exam];
    if (slot == -1) {
      continue;
    }
    for (const PoolDemand& demand : problem.exam_pool_demands[exam]) {
      slot_loads[slot, demand.pool] += demand.load;
    }
  }
  return slot_loads;
}

void diagnose_conflicts_and_proximity(
    const ProblemData& problem,
    const SlotEvaluator& evaluator,
    Span<const int> schedule,
    ScheduleDiagnostics& diagnostics
) {
  for (int exam : problem.exams()) {
    const int slot = schedule[exam];
    const auto [conflict_exams, shared_counts] = problem.conflicts_csr[exam];
    const Span<const double> weights = evaluator.conflict_weights(exam);
    for (int neighbor_index = 0; neighbor_index < conflict_exams.size(); ++neighbor_index) {
      const int neighbor = conflict_exams[neighbor_index];
      if (neighbor <= exam) {
        continue;
      }
      const int neighbor_slot = schedule[neighbor];
      if (slot == neighbor_slot) {
        diagnostics.student_conflicts += shared_counts[neighbor_index];
        ++diagnostics.student_conflict_pairs;
      } else {
        diagnostics.proximity_penalty +=
            weights[neighbor_index] * evaluator.proximity_penalty(slot, neighbor_slot);
      }
    }
  }
}

void diagnose_pool_loads(
    const ProblemData& problem,
    const SlotEvaluator& evaluator,
    Span<const int> schedule,
    ScheduleDiagnostics& diagnostics
) {
  const Matrix<SlotLoad> slot_loads = build_slot_loads(problem, schedule);
  for (int slot : problem.slots()) {
    for (int pool = 0; pool < problem.num_room_pools; ++pool) {
      const SlotLoad load = slot_loads[slot, pool];
      if (!problem.pool_limits[pool].accepts(load)) {
        ++diagnostics.pool_violations;
      }
      if (evaluator.has_high_load_penalty()) {
        diagnostics.high_load_penalty += evaluator.pool_load_penalty(pool, load);
      }
    }
  }
}

}  // namespace

SlotEvaluator::SlotEvaluator(const ProblemData& problem, const Params& params)
    : problem_(&problem),
      proximity_penalties_(build_proximity_penalties(problem, params)),
      conflict_weights_(build_conflict_weights(problem)),
      high_load_penalty_weight_(params.high_load_penalty_weight()),
      high_load_threshold_(params.high_load_threshold()),
      inverse_high_load_headroom_(1.0 / (1.0 - params.high_load_threshold())) {}

auto SlotEvaluator::pool_load_penalty(int pool, SlotLoad load) const noexcept -> double {
  if (high_load_penalty_weight_ <= 0.0) {
    return 0.0;
  }
  const auto squared_excess = [this](double usage, double limit) noexcept -> double {
    if (limit <= 0.0) {
      return 0.0;
    }
    const double utilization = usage / limit;
    if (utilization <= high_load_threshold_) {
      return 0.0;
    }
    const double excess = (utilization - high_load_threshold_) * inverse_high_load_headroom_;
    return excess * excess;
  };
  const CapacityLimit limit = problem_->pool_limits[pool];
  const double room_excess = squared_excess(double(load.min_rooms), double(limit.rooms));
  const double seat_excess = squared_excess(double(load.students), double(limit.seats));
  return high_load_penalty_weight_ * (room_excess + seat_excess);
}

auto SlotEvaluator::evaluate_schedule(Span<const int> schedule) const -> double {
  assert(schedule.size() == problem_->num_exams);
  double total = 0.0;
  for (int exam : problem_->exams()) {
    const int slot = schedule[exam];
    if (slot == -1) {
      continue;
    }
    const Span<const int> conflict_exams = problem_->conflicts_csr[exam].indices;
    const Span<const double> weights = conflict_weights_[exam];
    for (int neighbor_index = 0; neighbor_index < conflict_exams.size(); ++neighbor_index) {
      const int neighbor = conflict_exams[neighbor_index];
      if (neighbor <= exam) {
        continue;
      }
      const int neighbor_slot = schedule[neighbor];
      if (neighbor_slot == -1) {
        continue;
      }
      total += weights[neighbor_index] * proximity_penalties_[slot, neighbor_slot];
    }
  }
  if (has_high_load_penalty()) {
    total += evaluate_high_load_penalty(schedule);
  }
  return total;
}

auto SlotEvaluator::evaluate_high_load_penalty(Span<const int> schedule) const -> double {
  const Matrix<SlotLoad> slot_loads = build_slot_loads(*problem_, schedule);
  double total = 0.0;
  for (int slot : problem_->slots()) {
    for (int pool = 0; pool < problem_->num_room_pools; ++pool) {
      total += pool_load_penalty(pool, slot_loads[slot, pool]);
    }
  }
  return total;
}

auto SlotEvaluator::delta_single(Span<const int> schedule, SingleMoveQuery query) const -> double {
  const int current_slot = schedule[query.exam];
  if (query.new_slot == current_slot) {
    return 0.0;
  }

  const Span<const int> conflict_exams = problem_->conflicts_csr[query.exam].indices;
  const Span<const double> weights = conflict_weights_[query.exam];
  double delta = 0.0;

  for (int neighbor_index = 0; neighbor_index < conflict_exams.size(); ++neighbor_index) {
    const int conflict_exam = conflict_exams[neighbor_index];
    if (conflict_exam == query.ignore_exam) {
      continue;
    }
    const int conflict_slot = schedule[conflict_exam];
    if (conflict_slot == -1) {
      continue;
    }
    double penalty_difference = proximity_penalties_[query.new_slot, conflict_slot];
    if (current_slot != -1) {
      penalty_difference -= proximity_penalties_[current_slot, conflict_slot];
    }
    delta += weights[neighbor_index] * penalty_difference;
  }
  return delta;
}

auto SlotEvaluator::delta_move(Span<const int> schedule, int exam, int new_slot) const -> double {
  return delta_single(schedule, {.exam = exam, .new_slot = new_slot, .ignore_exam = -1});
}

auto SlotEvaluator::delta_swap(Span<const int> schedule, int exam_1, int exam_2) const -> double {
  const int slot_1 = schedule[exam_1];
  const int slot_2 = schedule[exam_2];
  assert(slot_1 >= 0 && slot_2 >= 0);

  // Ignore the partner exam on both sides: their mutual time distance is symmetric and unchanged.
  const double delta_1 =
      delta_single(schedule, {.exam = exam_1, .new_slot = slot_2, .ignore_exam = exam_2});
  const double delta_2 =
      delta_single(schedule, {.exam = exam_2, .new_slot = slot_1, .ignore_exam = exam_1});
  return delta_1 + delta_2;
}

auto SlotEvaluator::delta_symmetric_reassignments(
    Span<const int> schedule,
    SymmetricReassignment reassignment
) const -> double {
  assert(reassignment.exams.size() == reassignment.new_slots.size());
  double delta = 0.0;
  for (int index = 0; index < reassignment.exams.size(); ++index) {
    const int exam = reassignment.exams[index];
    const int old_slot = schedule[exam];
    const int new_slot = reassignment.new_slots[index];
    const Span<const int> conflict_exams = problem_->conflicts_csr[exam].indices;
    const Span<const double> weights = conflict_weights_[exam];

    for (int neighbor_index = 0; neighbor_index < conflict_exams.size(); ++neighbor_index) {
      const int neighbor = conflict_exams[neighbor_index];
      if (reassignment.in_subset[neighbor] != 0) {
        continue;
      }
      const int neighbor_slot = schedule[neighbor];
      if (neighbor_slot == -1) {
        continue;
      }
      delta += weights[neighbor_index]
               * (proximity_penalties_[new_slot, neighbor_slot]
                  - proximity_penalties_[old_slot, neighbor_slot]);
    }
  }
  return delta;
}

auto diagnose_schedule(
    const ProblemData& problem,
    const Vector<int>& schedule,
    const Params& params
) -> ScheduleDiagnostics {
  if (schedule.size() != problem.num_exams) {
    throw invalid_argument(
        "Schedule length ({}) must match the number of exams ({})",
        schedule.size(),
        problem.num_exams
    );
  }

  ScheduleDiagnostics diagnostics;
  for (int exam : problem.exams()) {
    const int slot = schedule[exam];
    if (slot < 0 || slot >= problem.num_slots) {
      throw invalid_argument(
          "Exam '{}' assigned to out-of-range slot {}", problem.exam_codes[exam], slot
      );
    }
    if (!std::ranges::binary_search(problem.feasible_slots_by_exam[exam], slot)) {
      ++diagnostics.infeasible_slot_assignments;
    }
  }

  const SlotEvaluator evaluator(problem, params);
  diagnose_conflicts_and_proximity(problem, evaluator, schedule, diagnostics);
  diagnose_pool_loads(problem, evaluator, schedule, diagnostics);
  return diagnostics;
}

auto evaluate_schedule(
    const ProblemData& problem,
    const Vector<int>& schedule,
    const Params& params
) -> double {
  validate_schedule(problem, schedule);
  return SlotEvaluator(problem, params).evaluate_schedule(schedule);
}

}  // namespace cetp::evaluation
