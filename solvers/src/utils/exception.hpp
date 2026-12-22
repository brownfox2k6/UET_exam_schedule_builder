#pragma once

#include <format>
#include <stdexcept>
#include <utility>

namespace cetp {

template <typename... Args>
[[nodiscard]] auto invalid_argument(std::format_string<Args...> format_string, Args&&... args)
    -> std::invalid_argument {
  return std::invalid_argument(std::format(format_string, std::forward<Args>(args)...));
}

}  // namespace cetp
