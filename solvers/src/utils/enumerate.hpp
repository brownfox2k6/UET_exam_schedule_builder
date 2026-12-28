#pragma once

#include <concepts>
#include <iterator>
#include <ranges>
#include <type_traits>
#include <utility>

namespace cetp {

/**
 * View adaptor yielding `(int index, reference value)` pairs starting at `start_index` (default 0).
 *
 * Uses `int` rather than `std::ptrdiff_t` to match the repository's 32-bit ID and container index
 * types cleanly under `-Wconversion -Werror`, and behaves identically across GCC, Clang, and MSVC.
 */
template <std::ranges::view View>
class EnumeratedView : public std::ranges::view_interface<EnumeratedView<View>> {
public:
  template <bool IsConst>
  class Iterator {
  public:
    using Base = std::conditional_t<IsConst, const View, View>;
    using UnderlyingIterator = std::ranges::iterator_t<Base>;
    using UnderlyingSentinel = std::ranges::sentinel_t<Base>;
    using Reference = std::ranges::range_reference_t<Base>;
    using iterator_concept = std::input_iterator_tag;
    using value_type = std::pair<int, std::ranges::range_value_t<Base>>;
    using difference_type = std::ranges::range_difference_t<Base>;

    constexpr Iterator() = default;

    constexpr Iterator(UnderlyingIterator current, int index) noexcept(
        std::is_nothrow_move_constructible_v<UnderlyingIterator>
    )
        : current_(std::move(current)),
          index_(index) {}

    [[nodiscard]] constexpr auto operator*() const -> std::pair<int, Reference> {
      return {index_, *current_};
    }

    constexpr auto operator++() -> Iterator& {
      ++current_;
      ++index_;
      return *this;
    }

    constexpr void operator++(int) { ++(*this); }

    [[nodiscard]] constexpr auto operator==(const Iterator& other) const -> bool
      requires std::equality_comparable<UnderlyingIterator>
    {
      return current_ == other.current_;
    }

    [[nodiscard]] constexpr auto operator==(const UnderlyingSentinel& end) const -> bool {
      return current_ == end;
    }

  private:
    UnderlyingIterator current_{};
    int index_ = 0;
  };

  constexpr explicit EnumeratedView(View view, int start_index = 0) noexcept(
      std::is_nothrow_move_constructible_v<View>
  )
      : view_(std::move(view)),
        start_index_(start_index) {}

  [[nodiscard]] constexpr auto begin() -> Iterator<false> {
    return {std::ranges::begin(view_), start_index_};
  }

  [[nodiscard]] constexpr auto end() -> std::ranges::sentinel_t<View> {
    return std::ranges::end(view_);
  }

  [[nodiscard]] constexpr auto begin() const
    requires std::ranges::range<const View>
  {
    return Iterator<true>{std::ranges::begin(view_), start_index_};
  }

  [[nodiscard]] constexpr auto end() const
    requires std::ranges::range<const View>
  {
    return std::ranges::end(view_);
  }

  [[nodiscard]] constexpr auto size()
    requires std::ranges::sized_range<View>
  {
    return std::ranges::size(view_);
  }

  [[nodiscard]] constexpr auto size() const
    requires std::ranges::sized_range<const View>
  {
    return std::ranges::size(view_);
  }

private:
  View view_;
  int start_index_ = 0;
};

namespace detail {

struct BoundEnumerateAdaptor : std::ranges::range_adaptor_closure<BoundEnumerateAdaptor> {
  int start_index = 0;

  template <std::ranges::viewable_range Range>
    requires std::ranges::input_range<Range>
  [[nodiscard]] constexpr auto operator()(Range&& range) const
      -> EnumeratedView<std::views::all_t<Range>> {
    return EnumeratedView<std::views::all_t<Range>>(
        std::views::all(std::forward<Range>(range)), start_index
    );
  }
};

struct EnumerateAdaptor : std::ranges::range_adaptor_closure<EnumerateAdaptor> {
  template <std::ranges::viewable_range Range>
    requires std::ranges::input_range<Range>
  [[nodiscard]] constexpr auto operator()(Range&& range, int start_index = 0) const
      -> EnumeratedView<std::views::all_t<Range>> {
    return EnumeratedView<std::views::all_t<Range>>(
        std::views::all(std::forward<Range>(range)), start_index
    );
  }

  [[nodiscard]] constexpr auto operator()(int start_index) const noexcept -> BoundEnumerateAdaptor {
    return {.start_index = start_index};
  }
};

}  // namespace detail

/**
 * Adapts `range` into an `int`-indexed view starting at `start_index` (default 0).
 * Supports `enumerate(range)`, `enumerate(range, start)`, `range | enumerate`, and
 * `range | enumerate(start)`.
 */
inline constexpr detail::EnumerateAdaptor enumerate{};

}  // namespace cetp

template <typename View>
inline constexpr bool std::ranges::enable_borrowed_range<cetp::EnumeratedView<View>> =
    std::ranges::enable_borrowed_range<View>;
