#pragma once

#include <algorithm>
#include <cassert>
#include <type_traits>

#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp {

/** Generic 2D dense matrix backed by a flat contiguous 1D vector. */
template <typename T>
class Matrix {
public:
  Matrix() noexcept = default;

  /** Initializes a matrix of size `rows` x `cols` with a default value. */
  Matrix(int rows, int cols, T value = T())
      : num_rows_(rows),
        num_cols_(cols) {
    assert(num_rows_ > 0 && num_cols_ > 0);
    data_.assign(num_rows_ * num_cols_, value);
  }

  [[nodiscard]] auto data() const noexcept -> const Vector<T>& { return data_; }
  [[nodiscard]] auto num_rows() const noexcept -> int { return num_rows_; }
  [[nodiscard]] auto num_cols() const noexcept -> int { return num_cols_; }
  [[nodiscard]] auto num_elements() const noexcept -> int { return data_.size(); }

  /** Accesses the element at `[row, col]`. */
  [[nodiscard]] auto operator[](int row, int col) noexcept -> T& {
    assert(row >= 0 && row < num_rows_);
    assert(col >= 0 && col < num_cols_);
    return data_[(row * num_cols_) + col];
  }

  [[nodiscard]] auto operator[](int row, int col) const noexcept -> const T& {
    assert(row >= 0 && row < num_rows_);
    assert(col >= 0 && col < num_cols_);
    return data_[(row * num_cols_) + col];
  }

  /** Returns a contiguous mutable view of `row`. */
  [[nodiscard]] auto row(int row) noexcept -> Span<T> {
    assert(row >= 0 && row < num_rows_);
    return {data_.data() + (row * num_cols_), num_cols_};
  }

  /** Returns a contiguous read-only view of `row`. */
  [[nodiscard]] auto row(int row) const noexcept -> Span<const T> {
    assert(row >= 0 && row < num_rows_);
    return {data_.data() + (row * num_cols_), num_cols_};
  }

  /** Fills the entire matrix with `value`. */
  void fill(T value) noexcept(std::is_nothrow_copy_assignable_v<T>) {
    std::ranges::fill(data_, value);
  }

private:
  Vector<T> data_;
  int num_rows_ = 0;
  int num_cols_ = 0;
};

}  // namespace cetp
