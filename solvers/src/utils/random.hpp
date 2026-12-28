#pragma once

#include <cassert>
#include <cstdint>
#include <random>

namespace cetp {

inline constexpr uint64_t DEFAULT_BASE_SEED = 42;

/** Creates a deterministic MT19937 engine seeded from a 64-bit base seed. */
[[nodiscard]] inline auto make_random_engine(uint64_t base_seed) -> std::mt19937 {
  std::seed_seq seed_sequence{uint32_t(base_seed), uint32_t(base_seed >> 32)};
  return std::mt19937(seed_sequence);
}

/** Creates an independent MT19937 stream for parallel workers sharing a base seed. */
[[nodiscard]] inline auto make_random_engine(uint64_t base_seed, int stream) -> std::mt19937 {
  std::seed_seq seed_sequence{
      uint32_t(base_seed),
      uint32_t(base_seed >> 32),
      uint32_t(stream),
      0x9e3779b9U  // Golden-ratio seed mixer
  };
  return std::mt19937(seed_sequence);
}

/** Returns a uniform random integer in the half-open interval [min_inclusive, max_exclusive). */
[[nodiscard]] inline auto random_int(
    std::mt19937& engine,
    int min_inclusive,
    int max_exclusive
) noexcept -> int {
  assert(min_inclusive < max_exclusive);
  return std::uniform_int_distribution<int>(min_inclusive, max_exclusive - 1)(engine);
}

/** Returns a uniform random integer in the closed interval [min_inclusive, max_inclusive]. */
[[nodiscard]] inline auto random_int_inclusive(
    std::mt19937& engine,
    int min_inclusive,
    int max_inclusive
) noexcept -> int {
  assert(min_inclusive <= max_inclusive);
  return std::uniform_int_distribution<int>(min_inclusive, max_inclusive)(engine);
}

/** Combines two 32-bit MT19937 draws into a full 64-bit unsigned value (e.g. a sub-stream seed). */
[[nodiscard]] inline auto random_uint64(std::mt19937& engine) noexcept -> uint64_t {
  const auto high = uint64_t(engine());
  const auto low = uint64_t(engine());
  return (high << 32) | low;
}

/** Returns a uniform random double in the half-open interval [min_inclusive, max_exclusive). */
[[nodiscard]] inline auto random_double(
    std::mt19937& engine,
    double min_inclusive,
    double max_exclusive
) noexcept -> double {
  assert(min_inclusive < max_exclusive);
  return std::uniform_real_distribution<double>(min_inclusive, max_exclusive)(engine);
}

}  // namespace cetp
