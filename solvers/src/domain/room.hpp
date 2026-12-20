#pragma once

#include <string>
#include <utility>

#include "utils/exception.hpp"

namespace cetp {

/**
 * Immutable physical examination room characterized by seat capacity and campus.
 */
class Room {
public:
  Room(std::string code, int capacity, std::string campus) {
    if (code.empty()) {
      throw invalid_argument("Room code cannot be empty");
    }
    if (capacity <= 0) {
      throw invalid_argument("Room '{}': capacity must be positive (got: {})", code, capacity);
    }
    if (campus.empty()) {
      throw invalid_argument("Room '{}': campus cannot be empty", code);
    }
    code_ = std::move(code);
    capacity_ = capacity;
    campus_ = std::move(campus);
  }

  [[nodiscard]] auto code() const noexcept -> const std::string& { return code_; }
  [[nodiscard]] auto capacity() const noexcept -> int { return capacity_; }
  [[nodiscard]] auto campus() const noexcept -> const std::string& { return campus_; }

private:
  std::string code_;
  int capacity_ = 0;
  std::string campus_;
};  // class Room

}  // namespace cetp
