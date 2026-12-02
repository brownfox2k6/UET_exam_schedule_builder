#pragma once

#include <stdexcept>
#include <string>
#include <utility>

namespace cetp {

/**
 * Immutable physical examination venue characterized by seat capacity and campus location.
 */
class Room {
public:
  Room(std::string code, int capacity, std::string location) {
    if (code.empty()) {
      throw std::invalid_argument("Room code cannot be empty");
    }
    if (capacity <= 0) {
      throw std::invalid_argument("Room capacity must be positive");
    }
    if (location.empty()) {
      throw std::invalid_argument("Room location cannot be empty");
    }
    code_ = std::move(code);
    capacity_ = capacity;
    location_ = std::move(location);
  }

  [[nodiscard]] auto code() const noexcept -> const std::string& { return code_; }
  [[nodiscard]] auto capacity() const noexcept -> int { return capacity_; }
  [[nodiscard]] auto location() const noexcept -> const std::string& { return location_; }

private:
  std::string code_;
  int capacity_ = 0;
  std::string location_;
};  // class Room

}  // namespace cetp
