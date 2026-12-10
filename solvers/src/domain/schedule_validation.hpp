#pragma once

#include "domain/problem_data.hpp"
#include "utils/vector.hpp"

namespace cetp {

/** Checks a complete schedule against slot-length, feasible-slot, and student-conflict rules. */
void validate_slot_conflicts(const ProblemData& problem, const Vector<int>& schedule);

/** Checks a complete schedule against conflict rules and Stage-1 global/pool capacity bounds. */
void validate_schedule(const ProblemData& problem, const Vector<int>& schedule);

}  // namespace cetp
