#include "rooms/room_allocator.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ranges>
#include <utility>

#include <ortools/sat/cp_model.h>
#include <ortools/sat/cp_model.pb.h>
#include <ortools/sat/cp_model_solver.h>
#include <ortools/sat/model.h>
#include <ortools/sat/sat_parameters.pb.h>

#include "domain/problem_data.hpp"
#include "domain/schedule_validation.hpp"
#include "domain/types.hpp"
#include "rooms/params.hpp"
#include "rooms/room_assignment.hpp"
#include "utils/enumerate.hpp"
#include "utils/jagged_array.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

#ifndef NDEBUG
#include "rooms/room_diagnostics.hpp"
#endif

namespace cetp::rooms {
namespace {

namespace sat = operations_research::sat;

// Non-negative 31-bit mask for OR-Tools `SatParameters::random_seed` (int32).
constexpr uint64_t SEED_MASK = 0x7fffffffULL;
constexpr int SINGLE_SEARCH_WORKER = 1;
constexpr int FULL_LINEARIZATION_LEVEL = 2;
constexpr int UNSET_CAMPUS_INDEX = -1;

// Pairs a candidate room ID with the 0/1 variable deciding whether a section uses that room.
struct RoomUse {
  RoomId room = 0;
  sat::BoolVar choice;
};

// Pairs a campus ID with a section's 0/1 indicator that the section is placed at that campus.
struct CampusIndicator {
  CampusId campus = 0;
  sat::BoolVar indicator;
};

// Result of optimizing room assignment for a single independent time slot, carrying explicit
// global exam-section IDs paired 1-to-1 with `rooms_by_section` rows.
struct SlotSolveMetrics {
  double elapsed_seconds = 0.0;
  double objective_gap = 0.0;
  double relative_gap = 0.0;
};

struct SlotSolution {
  bool attempted = false;
  RoomAssignmentStatus status = RoomAssignmentStatus::OPTIMAL;
  SlotSolveMetrics metrics{};
  int64_t extra_campuses = 0;
  int64_t unused_capacity = 0;
  Vector<SectionId> section_ids{};         // NOLINT(readability-redundant-member-init)
  JaggedArray<RoomId> rooms_by_section{};  // NOLINT(readability-redundant-member-init)
};

[[nodiscard]] auto map_solver_status(sat::CpSolverStatus status) noexcept -> RoomAssignmentStatus {
  switch (status) {
    using enum sat::CpSolverStatus;
  case OPTIMAL:
    return RoomAssignmentStatus::OPTIMAL;
  case FEASIBLE:
    return RoomAssignmentStatus::FEASIBLE;
  case INFEASIBLE:
    return RoomAssignmentStatus::INFEASIBLE;
  default:
    return RoomAssignmentStatus::UNKNOWN;
  }
}

// Formulates and solves room allocation for one independent time slot as a 0-1 CP-SAT model:
// - Hard constraints: enough seats per section, one campus per section, <= 1 section per room.
// - Lexicographic objective (encoded via exact integer weights):
//     1. Minimize total opened rooms, 2. Minimize exam campus splits, 3. Minimize unused seats.
class SlotSolver {
public:
  SlotSolver(const ProblemData& problem, Span<const ExamId> slot_exams)
      : problem_(&problem),
        slot_exams_(slot_exams),
        section_campus_indices_(problem.campuses.count(), UNSET_CAMPUS_INDEX) {
    section_campus_variables_.reserve(problem.campuses.count());
  }

  [[nodiscard]] auto solve(double time_limit, int solver_seed) -> SlotSolution {
    build_model();

    sat::SatParameters sat_params;
    sat_params.set_max_time_in_seconds(time_limit);
    // Use 1 internal worker so CP-SAT stays deterministic; parallelism runs across slots in OpenMP.
    sat_params.set_num_search_workers(SINGLE_SEARCH_WORKER);
    // Single-worker CP-SAT defaults to linearization_level=1, which leaves boolean implications
    // unlinearized in the LP relaxation; level 2 restores a tight LP bound on 0-1 room models.
    sat_params.set_linearization_level(FULL_LINEARIZATION_LEVEL);
    sat_params.set_random_seed(solver_seed);

    sat::Model solver;
    solver.Add(sat::NewSatParameters(sat_params));
    const sat::CpSolverResponse response = sat::SolveCpModel(model_.Build(), &solver);

    assert(response.status() != sat::CpSolverStatus::MODEL_INVALID);
    const RoomAssignmentStatus status = map_solver_status(response.status());
    SlotSolveMetrics metrics{.elapsed_seconds = std::max(0.0, response.wall_time())};
    if (!is_found(status)) {
      return {
          .attempted = true,
          .status = status,
          .metrics = metrics,
      };
    }
    if (status == RoomAssignmentStatus::FEASIBLE) {
      const double objective_value = response.objective_value();
      const double best_bound = response.best_objective_bound();
      metrics.objective_gap = std::abs(objective_value - best_bound);
      metrics.relative_gap = metrics.objective_gap / std::max(1.0, std::abs(objective_value));
    }
    return extract_solution(response, status, metrics);
  }

private:
  void build_model() {
    for (ExamId exam : slot_exams_) {
      add_exam_constraints(exam);
    }
    const int64_t max_slot_capacity = add_exclusive_room_constraints();
    set_weighted_objective(max_slot_capacity);
  }

  // Adds per-section constraints for an exam and, if it has 2+ sections, penalizes campus splits.
  void add_exam_constraints(ExamId exam) {
    const auto exam_sections = problem_->exams.sections_of(exam);
    const int section_count = int(exam_sections.size());
    const bool multi_section = section_count > 1;
    if (multi_section) {
      section_campus_indicators_.clear();
    }
    for (SectionId section : exam_sections) {
      add_section_constraints(section, multi_section);
    }
    if (multi_section) {
      add_exam_campus_penalty(section_count);
    }
  }

  void add_section_constraints(SectionId section, bool track_exam_campuses) {
    section_campus_variables_.clear();
    std::ranges::fill(section_campus_indices_, UNSET_CAMPUS_INDEX);

    sat::LinearExpr section_capacity;
    sat::LinearExpr section_rooms;

    // Create one 0/1 decision variable per eligible room: `choice == 1` iff this section uses it.
    for (RoomId room : problem_->sections.eligible_rooms[section]) {
      const sat::BoolVar choice = model_.NewBoolVar();
      room_choices_.push_back(choice);
      room_uses_.push_back({.room = room, .choice = choice});

      const int seats = problem_->rooms.capacities[room];
      section_capacity += seats * choice;
      section_rooms += choice;
      opened_capacity_ += seats * choice;
      room_count_ += choice;

      // Lazily create one 0/1 variable per campus reachable by this section.
      // `AddImplication(choice, campus_variable)` forces the campus flag to 1 when room is used.
      const CampusId campus = problem_->rooms.campus_ids[room];
      int& campus_index = section_campus_indices_[campus];
      if (campus_index == UNSET_CAMPUS_INDEX) {
        campus_index = section_campus_variables_.size();
        const sat::BoolVar campus_variable = model_.NewBoolVar();
        section_campus_variables_.push_back(campus_variable);
        if (track_exam_campuses) {
          section_campus_indicators_.push_back({.campus = campus, .indicator = campus_variable});
        }
      }
      model_.AddImplication(choice, section_campus_variables_[campus_index]);
    }

    // Hard section constraints:
    // - AddExactlyOne: sum(campus flags) == 1, keeping all rooms of this section on one campus.
    // - Single-room (e.g. oral) sections occupy exactly 1 room regardless of student count.
    //   `opened_capacity_` still includes their chosen room so CP-SAT prefers smaller rooms for
    //   single-room sections; reported `unused_capacity` excludes them to match room diagnostics.
    // - Seated sections enforce `section_rooms >= min_rooms` and `section_capacity >= students`.
    model_.AddExactlyOne(section_campus_variables_.std_vector());
    if (problem_->sections.is_single_room[section] != 0) {
      model_.AddEquality(section_rooms, 1);
    } else {
      model_.AddGreaterOrEqual(section_rooms, problem_->sections.min_rooms[section]);
      model_.AddGreaterOrEqual(section_capacity, problem_->sections.student_counts[section]);
    }
  }

  // Penalizes distinct campuses spanned by a multi-section exam.
  // For each campus shared by 2+ sections, creates `exam_campus_indicator` with
  // `indicator => exam_campus_indicator` (no reverse implication is needed because minimizing
  // `exam_campus_spans_` drives unused flags to 0). Since each exam uses >= 1 campus, minimizing
  // `exam_campus_spans_` equals minimizing `extra_campuses` (= distinct_campuses - 1 per exam).
  void add_exam_campus_penalty(int section_count) {
    assert(!section_campus_indicators_.empty());
    std::ranges::stable_sort(section_campus_indicators_, {}, &CampusIndicator::campus);
    if (section_campus_indicators_.front().campus == section_campus_indicators_.back().campus) {
      return;
    }

    int eligible_campuses = 0;
    for (const auto campus_indicators :
         section_campus_indicators_
             | std::views::chunk_by(
                 [](const CampusIndicator& left, const CampusIndicator& right) -> bool {
                   return left.campus == right.campus;
                 }
             )) {
      if (campus_indicators.size() == 1) {
        // Only one section can use this campus, so its section flag directly serves as exam flag.
        exam_campus_spans_ += campus_indicators.front().indicator;
      } else {
        const sat::BoolVar exam_campus_indicator = model_.NewBoolVar();
        for (const CampusIndicator& entry : campus_indicators) {
          model_.AddImplication(entry.indicator, exam_campus_indicator);
        }
        exam_campus_spans_ += exam_campus_indicator;
      }
      ++eligible_campuses;
    }
    // An exam can span at most `min(section_count, eligible_campuses)` campuses (-1 for baseline).
    max_extra_campuses_ += std::min(section_count, eligible_campuses) - 1;
  }

  // Enforces hard room exclusivity: each room serves at most one section in this slot.
  // Sorting `room_uses_` by room ID groups all sections competing for the same room so we can add
  // `AddAtMostOne` (`sum(choices) <= 1`). Returns total seat capacity of all candidate rooms.
  [[nodiscard]] auto add_exclusive_room_constraints() -> int64_t {
    std::ranges::stable_sort(room_uses_, {}, &RoomUse::room);

    int64_t max_slot_capacity = 0;
    Vector<sat::BoolVar> room_choice_variables;
    for (const auto uses_for_room :
         room_uses_ | std::views::chunk_by([](const RoomUse& left, const RoomUse& right) -> bool {
           return left.room == right.room;
         })) {
      const RoomId room = uses_for_room.front().room;
      if (uses_for_room.size() > 1) {
        room_choice_variables.assign_range(uses_for_room | std::views::transform(&RoomUse::choice));
        model_.AddAtMostOne(room_choice_variables.std_vector());
      }
      max_slot_capacity += problem_->rooms.capacities[room];
    }
    return max_slot_capacity;
  }

  // Encodes strict 3-level lexicographic priority into one linear objective (like place values):
  // - `campus_weight = max_slot_capacity + 1`: saving 1 campus split beats any seat-waste delta.
  // - `room_weight = campus_weight * (max_extra_campuses_ + 1)`: saving 1 room beats the worst
  //   combined penalty of campus splits and seat capacity.
  // Minimizing `opened_capacity_` is equivalent to minimizing `unused_capacity` (demand is fixed).
  void set_weighted_objective(int64_t max_slot_capacity) {
    const int64_t campus_weight = max_slot_capacity + 1;
    const int64_t room_weight = campus_weight * (max_extra_campuses_ + 1);
    model_.Minimize(
        room_count_ * room_weight + exam_campus_spans_ * campus_weight + opened_capacity_
    );
  }

  // Appends chosen rooms for `section` to `solution`, updates `unused_capacity`, and returns the
  // number of campuses newly used by `exam` in this section.
  [[nodiscard]] auto extract_section_rooms(
      const sat::CpSolverResponse& response,
      ExamId exam,
      SectionId section,
      int& choice_index,
      Vector<ExamId>& exam_campus_stamp,
      SlotSolution& solution
  ) const -> int {
    const bool is_single_room = problem_->sections.is_single_room[section] != 0;
    if (!is_single_room) {
      solution.unused_capacity -= int64_t(problem_->sections.student_counts[section]);
    }
    int new_campuses = 0;
    for (RoomId room : problem_->sections.eligible_rooms[section]) {
      if (!sat::SolutionBooleanValue(response, room_choices_[choice_index++])) {
        continue;
      }
      solution.rooms_by_section.append(room);
      if (!is_single_room) {
        solution.unused_capacity += int64_t(problem_->rooms.capacities[room]);
      }
      if (const CampusId campus = problem_->rooms.campus_ids[room];
          exam_campus_stamp[campus] != exam) {
        exam_campus_stamp[campus] = exam;
        ++new_campuses;
      }
    }
    solution.section_ids.push_back(section);
    solution.rooms_by_section.finish_row();
    return new_campuses;
  }

  // Reads chosen rooms from `response` in the exact order `room_choices_` was populated
  // (slot_exams_ -> exams.sections_of -> sections.eligible_rooms), recording explicit global
  // section IDs alongside each row and computing exact Stage-2 metrics in one pass.
  [[nodiscard]] auto extract_solution(
      const sat::CpSolverResponse& response,
      RoomAssignmentStatus status,
      SlotSolveMetrics metrics
  ) const -> SlotSolution {
    SlotSolution solution;
    solution.attempted = true;
    solution.status = status;
    solution.metrics = metrics;
    // Each room can be opened at most once per slot, bounding total assigned room entries.
    solution.rooms_by_section.reserve_num_elements(
        std::min(problem_->rooms.count(), room_choices_.size())
    );

    Vector<ExamId> exam_campus_stamp(problem_->campuses.count(), INVALID_EXAM);
    int choice_index = 0;
    for (ExamId exam : slot_exams_) {
      int exam_distinct_campuses = 0;
      for (SectionId section : problem_->exams.sections_of(exam)) {
        exam_distinct_campuses += extract_section_rooms(
            response, exam, section, choice_index, exam_campus_stamp, solution
        );
      }
      if (exam_distinct_campuses > 1) {
        solution.extra_campuses += int64_t(exam_distinct_campuses - 1);
      }
    }
    assert(choice_index == room_choices_.size());
    return solution;
  }

  const ProblemData* problem_ = nullptr;
  Span<const ExamId> slot_exams_;
  sat::CpModelBuilder model_;
  // All (section, room) BoolVars in traversal order, read back by `extract_solution`.
  Vector<sat::BoolVar> room_choices_;
  Vector<RoomUse> room_uses_;

  // Linear expressions combined into the weighted lexicographic objective.
  sat::LinearExpr room_count_;
  sat::LinearExpr opened_capacity_;
  sat::LinearExpr exam_campus_spans_;
  int64_t max_extra_campuses_ = 0;

  // Reusable per-section / per-exam scratch buffers to avoid repeated allocations.
  Vector<int> section_campus_indices_;
  Vector<sat::BoolVar> section_campus_variables_;
  Vector<CampusIndicator> section_campus_indicators_;
};

// Groups exams by assigned time slot via counting sort into a flat JaggedArray (one row per slot).
[[nodiscard]] auto group_exams_by_slot(const ProblemData& problem, ScheduleView schedule)
    -> JaggedArray<ExamId> {
  return JaggedArray<ExamId>::from_buckets(problem.slots.count(), [&](const auto& emit) -> void {
    for (ExamId exam : problem.exams.ids()) {
      emit(schedule[exam], exam);
    }
  });
}

// Merges independent per-slot solutions back into global section order [0, sections.count()).
// Uses all-or-nothing semantics: if any slot fails, returns an empty RoomAssignment.
[[nodiscard]] auto assemble_result(
    const ProblemData& problem,
    [[maybe_unused]] ScheduleView schedule,
    const JaggedArray<ExamId>& exams_by_slot,
    const Vector<SlotSolution>& slot_solutions
) -> RoomAssignment {
  auto overall_status = RoomAssignmentStatus::OPTIMAL;
  int non_empty_slot_count = 0;
  int optimal_slot_count = 0;
  int suboptimal_slot_count = 0;
  double max_slot_elapsed_seconds = 0.0;
  double total_objective_gap = 0.0;
  double max_slot_relative_gap = 0.0;

  for (SlotId slot : problem.slots.ids()) {
    if (!exams_by_slot[slot].empty()) {
      ++non_empty_slot_count;
    }
    const SlotSolution& solution = slot_solutions[slot];
    if (!solution.attempted) {
      continue;
    }
    overall_status = std::max(overall_status, solution.status);
    max_slot_elapsed_seconds = std::max(max_slot_elapsed_seconds, solution.metrics.elapsed_seconds);
    if (solution.status == RoomAssignmentStatus::OPTIMAL) {
      ++optimal_slot_count;
    } else if (solution.status == RoomAssignmentStatus::FEASIBLE) {
      ++suboptimal_slot_count;
      total_objective_gap += solution.metrics.objective_gap;
      max_slot_relative_gap = std::max(max_slot_relative_gap, solution.metrics.relative_gap);
    }
  }
  if (!is_found(overall_status)) {
    return {
        .status = overall_status,
        .non_empty_slot_count = non_empty_slot_count,
        .optimal_slot_count = optimal_slot_count,
        .suboptimal_slot_count = suboptimal_slot_count,
        .max_slot_elapsed_seconds = max_slot_elapsed_seconds,
        .total_objective_gap = total_objective_gap,
        .max_slot_relative_gap = max_slot_relative_gap,
    };
  }

  assert(optimal_slot_count + suboptimal_slot_count == non_empty_slot_count);
  assert(
      overall_status != RoomAssignmentStatus::OPTIMAL
      || (suboptimal_slot_count == 0 && total_objective_gap == 0.0)
  );

  Vector<Span<const RoomId>> rooms_by_section_spans(problem.sections.count());
  int room_count = 0;
  int64_t extra_campuses = 0;
  int64_t unused_capacity = 0;

  for (SlotId slot : problem.slots.ids()) {
    const SlotSolution& solution = slot_solutions[slot];
    assert(solution.section_ids.size() == solution.rooms_by_section.num_rows());
    room_count += solution.rooms_by_section.num_elements();
    extra_campuses += solution.extra_campuses;
    unused_capacity += solution.unused_capacity;
    for (const auto [index, section] : enumerate(solution.section_ids)) {
      rooms_by_section_spans[section] = solution.rooms_by_section[index];
    }
  }

  JaggedArray<RoomId> rooms_by_section;
  rooms_by_section.reserve_num_rows(problem.sections.count());
  rooms_by_section.reserve_num_elements(room_count);
  for (SectionId section : problem.sections.ids()) {
    rooms_by_section.append_row(rooms_by_section_spans[section]);
  }

#ifndef NDEBUG
  const RoomAssignmentDiagnostics diagnostics =
      diagnose_room_assignment(problem, schedule, rooms_by_section);
  assert(diagnostics.is_stage_2_feasible());
  assert(diagnostics.room_count == rooms_by_section.num_elements());
  assert(diagnostics.extra_campuses == extra_campuses);
  assert(diagnostics.unused_capacity == unused_capacity);
#endif

  return {
      .status = overall_status,
      .rooms_by_section = std::move(rooms_by_section),
      .extra_campuses = extra_campuses,
      .unused_capacity = unused_capacity,
      .non_empty_slot_count = non_empty_slot_count,
      .optimal_slot_count = optimal_slot_count,
      .suboptimal_slot_count = suboptimal_slot_count,
      .max_slot_elapsed_seconds = max_slot_elapsed_seconds,
      .total_objective_gap = total_objective_gap,
      .max_slot_relative_gap = max_slot_relative_gap,
  };
}

}  // namespace

auto assign_rooms(
    const ProblemData& problem,
    ScheduleView schedule,
    Params params,
    uint64_t base_seed
) -> RoomAssignment {
  validate_slot_and_conflict_rules(problem, schedule);
  const auto start_time = std::chrono::steady_clock::now();

  // Exams in different time slots never share rooms, so each non-empty slot is solved separately.
  const JaggedArray<ExamId> exams_by_slot = group_exams_by_slot(problem, schedule);
  const int workers = std::min(params.num_workers(), problem.slots.count());
  assert(workers >= 1);

  Vector<SlotSolution> slot_solutions(problem.slots.count());
  // Short-circuit only on INFEASIBLE (the most severe status) so mixed UNKNOWN/INFEASIBLE
  // schedules stay deterministic across worker counts.
  std::atomic<bool> abort_remaining{false};

#pragma omp parallel for schedule(dynamic) if (workers > 1) num_threads(workers)
  for (SlotId slot = 0; slot < problem.slots.count(); ++slot) {
    if (exams_by_slot[slot].empty() || abort_remaining.load(std::memory_order_relaxed)) {
      continue;
    }
    const int slot_seed = int((base_seed + uint64_t(slot)) & SEED_MASK);
    slot_solutions[slot] =
        SlotSolver(problem, exams_by_slot[slot]).solve(params.slot_time_limit(), slot_seed);
    if (slot_solutions[slot].status == RoomAssignmentStatus::INFEASIBLE) {
      abort_remaining.store(true, std::memory_order_relaxed);
    }
  }

  RoomAssignment assignment = assemble_result(problem, schedule, exams_by_slot, slot_solutions);
  assignment.elapsed_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
  return assignment;
}

}  // namespace cetp::rooms
