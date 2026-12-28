#pragma once

#include "utils/param_validation.hpp"

namespace cetp::rooms {

class Params {
public:
  [[nodiscard]] auto slot_time_limit() const noexcept -> double { return slot_time_limit_; }
  [[nodiscard]] auto num_workers() const noexcept -> int { return num_workers_; }

  void set_slot_time_limit(double slot_time_limit) {
    require_finite_positive(slot_time_limit, "RoomAssignmentParams.slot_time_limit");
    slot_time_limit_ = slot_time_limit;
  }

  void set_num_workers(int num_workers) {
    require_positive(num_workers, "RoomAssignmentParams.num_workers");
    num_workers_ = num_workers;
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  // Time limit (in seconds) for solving each independent time slot.
  double slot_time_limit_ = 15.0;
  int num_workers_ = 1;
};

}  // namespace cetp::rooms
