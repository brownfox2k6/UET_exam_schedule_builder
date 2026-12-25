#pragma once

#include <cstdint>

#include "domain/types.hpp"

namespace cetp {

inline constexpr PoolId INVALID_POOL = -1;
inline constexpr PoolId GLOBAL_POOL = 0;
inline constexpr PoolId FIRST_RESTRICTED_POOL = 1;

/** Aggregate minimum-seat and minimum-room demand or usage for one slot and room pool. */
struct SlotLoad {
  // NOLINTBEGIN(*-non-private-*)
  int students = 0;
  int min_rooms = 0;
  // NOLINTEND(*-non-private-*)

  constexpr auto operator+=(SlotLoad other) noexcept -> SlotLoad& {
    students += other.students;
    min_rooms += other.min_rooms;
    return *this;
  }

  constexpr auto operator-=(SlotLoad other) noexcept -> SlotLoad& {
    students -= other.students;
    min_rooms -= other.min_rooms;
    return *this;
  }

  [[nodiscard]] friend constexpr auto operator-(SlotLoad load) noexcept -> SlotLoad {
    return {.students = -load.students, .min_rooms = -load.min_rooms};
  }

  [[nodiscard]] friend constexpr auto operator+(SlotLoad left, SlotLoad right) noexcept
      -> SlotLoad {
    left += right;
    return left;
  }

  [[nodiscard]] friend constexpr auto operator-(SlotLoad left, SlotLoad right) noexcept
      -> SlotLoad {
    left -= right;
    return left;
  }

  friend constexpr auto operator==(SlotLoad, SlotLoad) noexcept -> bool = default;
};

/** Stage-1 upper bound for a room pool (pool 0 represents all rooms globally). */
struct CapacityLimit {
  // NOLINTBEGIN(*-non-private-*)
  int64_t seats = 0;
  int rooms = 0;
  // NOLINTEND(*-non-private-*)

  [[nodiscard]] constexpr auto accepts(SlotLoad load) const noexcept -> bool {
    return int64_t(load.students) <= seats && load.min_rooms <= rooms;
  }
};

/** Demand placed by an exam on one room pool (`pool == GLOBAL_POOL` is the global pool). */
struct PoolDemand {
  PoolId pool = GLOBAL_POOL;
  SlotLoad load;
};

/** Net `SlotLoad` change applied to a slot for one room pool. */
struct PoolLoadDelta {
  PoolId pool = INVALID_POOL;
  SlotLoad delta;
};

}  // namespace cetp
