#pragma once

#include <algorithm>
#include <cassert>
#include <concepts>
#include <ranges>
#include <utility>

#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp {

/**
 * Variable-length 2D array stored in flat contiguous memory (`values` + row `offsets`).
 * Provides cache-friendly row iteration via zero-copy `Span` views without nested heap vectors.
 */
template <typename T>
class JaggedArray {
public:
  JaggedArray() = default;

  /** Constructs directly from pre-built flat values and row offsets. */
  JaggedArray(Vector<T> values, Vector<int> offsets)
      : values_(std::move(values)),
        offsets_(std::move(offsets)) {
    assert(!offsets_.empty());
    assert(offsets_.front() == 0);
    assert(offsets_.back() == values_.size());
  }

  /**
   * Builds a `JaggedArray<T>` with `num_rows` rows via two-pass counting sort.
   * `for_each_entry(emit)` is invoked twice and must emit identical `(row_index, value)` pairs.
   */
  template <typename ForEachEntry>
  [[nodiscard]] static auto from_buckets(int num_rows, const ForEachEntry& for_each_entry)
      -> JaggedArray<T> {
    assert(num_rows >= 0);
    Vector<int> offsets(num_rows + 1, 0);
    for_each_entry([&offsets](int row_index, const T& /*value*/) -> void {
      assert(row_index >= 0 && row_index + 1 < offsets.size());
      ++offsets[row_index + 1];
    });
    for (int row_index = 0; row_index < num_rows; ++row_index) {
      offsets[row_index + 1] += offsets[row_index];
    }
    Vector<T> values(offsets.back());
    Vector<int> cursors = offsets;
    for_each_entry([&values, &cursors](int row_index, T value) -> void {
      assert(row_index >= 0 && row_index + 1 < cursors.size());
      assert(cursors[row_index] < values.size());
      values[cursors[row_index]++] = std::move(value);
    });
    assert(
        std::ranges::equal(
            Span<const int>{cursors}.first(num_rows), Span<const int>{offsets}.subspan(1)
        )
    );
    return {std::move(values), std::move(offsets)};
  }

  void reserve_num_rows(int num_rows) {
    assert(num_rows >= 0);
    offsets_.reserve(num_rows + 1);
  }

  void reserve_num_elements(int num_elements) {
    assert(num_elements >= 0);
    values_.reserve(num_elements);
  }

  void append(const T& value) { values_.push_back(value); }
  void append(T&& value) { values_.push_back(std::move(value)); }

  void finish_row() { offsets_.push_back(values_.size()); }

  template <std::ranges::input_range Range>
    requires std::convertible_to<std::ranges::range_reference_t<Range>, T>
  void append_row(Range&& row) {
    values_.append_range(std::forward<Range>(row));
    finish_row();
  }

  [[nodiscard]] auto num_rows() const noexcept -> int { return offsets_.size() - 1; }
  [[nodiscard]] auto num_elements() const noexcept -> int { return values_.size(); }
  [[nodiscard]] auto offsets() const noexcept -> const Vector<int>& { return offsets_; }

  [[nodiscard]] auto operator[](int row_index) noexcept -> Span<T> {
    assert(row_index >= 0 && row_index < num_rows());
    const int start = offsets_[row_index];
    const int end = offsets_[row_index + 1];
    return Span<T>{values_}.subspan(start, end - start);
  }

  [[nodiscard]] auto operator[](int row_index) const noexcept -> Span<const T> {
    assert(row_index >= 0 && row_index < num_rows());
    const int start = offsets_[row_index];
    const int end = offsets_[row_index + 1];
    return Span<const T>{values_}.subspan(start, end - start);
  }

  auto operator==(const JaggedArray&) const -> bool = default;

private:
  Vector<T> values_;
  Vector<int> offsets_{0};
};

}  // namespace cetp
