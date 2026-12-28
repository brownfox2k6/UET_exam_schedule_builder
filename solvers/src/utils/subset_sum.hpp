#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <functional>
#include <optional>
#include <ranges>

#include "utils/enumerate.hpp"
#include "utils/limits.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp {

/** Exact subset-sum queries for positive integer weights. */
class SubsetSum {
public:
  /**
   * Returns the minimum subset sum of `values` that is at least `target`.
   *
   * Preconditions: `!values.empty()`, all elements of `values` are positive, and `target > 0`.
   * Returns `std::nullopt` if `target` exceeds the sum of all `values`.
   */
  [[nodiscard]] static auto min_sum_to_reach(Span<const int> values, int target)
      -> std::optional<int> {
    assert(!values.empty());
    assert(target > 0);

    int min = values.front();
    int sum = 0;
    for (int value : values) {
      assert(value > 0);
      min = std::min(min, value);
      sum += value;
    }
    if (sum < target) {
      return std::nullopt;
    }
    if (sum == target) {
      return target;
    }
    if (min >= target) {
      return min;
    }

    Vector<uint8_t> reachable(target, 0);
    reachable[0] = 1;
    int max_reachable = 0;
    int best_sum = I32_MAX;
    for (int value : values) {
      relax_value(value, target, reachable, max_reachable, best_sum);
      if (best_sum == target) {
        break;
      }
    }
    return best_sum;
  }

  /**
   * Returns the minimum number of elements from `values` whose sum is at least `target`.
   *
   * Preconditions: `!values.empty()`, all elements of `values` are positive, and `target > 0`.
   * Returns `std::nullopt` if `target` exceeds the sum of all `values`.
   */
  [[nodiscard]] static auto min_size_to_reach(Span<const int> values, int target)
      -> std::optional<int> {
    assert(!values.empty());
    assert(target > 0);

    Vector<int> weights(std::from_range, values);
    std::ranges::sort(weights, std::ranges::greater{});
    int sum = 0;
    for (const auto [count, value] : enumerate(weights, 1)) {
      assert(value > 0);
      sum += value;
      if (sum >= target) {
        return count;
      }
    }
    return std::nullopt;
  }

private:
  static void relax_value(
      int value,
      int target,
      Vector<uint8_t>& reachable,
      int& max_reachable,
      int& best_sum
  ) noexcept {
    if (value >= target) {
      best_sum = std::min(best_sum, value);
      return;
    }
    for (int sum = max_reachable; sum >= 0; --sum) {
      if (reachable[sum] == 0) {
        continue;
      }
      if (const int next_sum = sum + value; next_sum >= target) {
        best_sum = std::min(best_sum, next_sum);
      } else {
        reachable[next_sum] = 1;
      }
    }
    max_reachable = std::min(target - 1, max_reachable + value);
  }
};

}  // namespace cetp
