#pragma once

#include <format>
#include <stdexcept>
#include <utility>

template <typename... Args>
[[nodiscard]] auto invalid_argument(std::format_string<Args...> fmt, Args&&... args)
    -> std::invalid_argument {
  return std::invalid_argument(std::format(fmt, std::forward<Args>(args)...));
}
