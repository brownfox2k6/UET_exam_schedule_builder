#pragma once

#include <cstdint>

#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp {

using ExamId = int;
using SectionId = int;
using StudentId = int;
using SlotId = int;
using RoomId = int;
using CampusId = int;
using PoolId = int;
using Timestamp = int64_t;

using Schedule = Vector<SlotId>;
using ScheduleView = Span<const SlotId>;

inline constexpr ExamId INVALID_EXAM = -1;
inline constexpr SectionId INVALID_SECTION = -1;
inline constexpr SlotId UNASSIGNED_SLOT = -1;
inline constexpr PoolId INVALID_POOL = -1;

inline constexpr PoolId GLOBAL_POOL = 0;
inline constexpr PoolId FIRST_RESTRICTED_POOL = 1;

}  // namespace cetp
