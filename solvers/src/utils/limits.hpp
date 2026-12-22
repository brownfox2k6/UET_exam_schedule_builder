#pragma once

#include <cstdint>
#include <limits>

namespace cetp {

inline constexpr int I32_MAX = std::numeric_limits<int>::max();
inline constexpr int I32_MIN = std::numeric_limits<int>::min();

inline constexpr int64_t I64_MAX = std::numeric_limits<int64_t>::max();
inline constexpr int64_t I64_MIN = std::numeric_limits<int64_t>::min();

inline constexpr double INF = std::numeric_limits<double>::infinity();

}  // namespace cetp
