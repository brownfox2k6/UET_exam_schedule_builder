#pragma once

#include "utils/param_validation.hpp"

namespace cetp::rooms {

class Params {
public:
  [[nodiscard]] auto slot_time_limit() const noexcept -> double { return slot_time_limit_; }
  [[nodiscard]] auto num_workers() const noexcept -> int { return num_workers_; }

  void set_slot_time_limit(double seconds) {
    require_finite_positive(seconds, "RoomAssignment.slot_time_limit");
    slot_time_limit_ = seconds;
  }

  void set_num_workers(int workers) {
    require_positive(workers, "RoomAssignment.num_workers");
    num_workers_ = workers;
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  // NOLINTBEGIN(*-magic-numbers)

  // Time limit (in seconds) for solving each independent time slot.
  double slot_time_limit_ = 15.0;
  int num_workers_ = 1;

  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::rooms
