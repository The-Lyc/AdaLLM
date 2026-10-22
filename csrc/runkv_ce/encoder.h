// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace runkv_ce {

constexpr uint64_t kMaxCopies = 65500;
constexpr uint64_t kMaxCopyBytes = 0xffffffffULL;
constexpr uint64_t kGpuAddressLimit = 1ULL << 49;
constexpr uint64_t kCommandAddressLimit = 1ULL << 40;
constexpr uint64_t kMaxEntryWords = 1ULL << 21;
constexpr uint64_t kControlWords = 18;  // Two timestamps and final completion.

struct Range {
  uint64_t address;
  uint64_t size;
};

struct Copy {
  uint64_t source;
  uint64_t destination;
  uint32_t size;
};

inline void require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}

inline uint64_t checked_end(uint64_t address, uint64_t size,
                            uint64_t limit = kGpuAddressLimit) {
  require(address != 0 && size != 0, "Addresses and sizes must be nonzero");
  require(address < limit && size <= limit - address,
          "Address range exceeds the supported address space");
  return address + size;
}

inline bool contains(const std::vector<Range>& ranges, uint64_t address,
                     uint64_t size) {
  for (const auto& range : ranges) {
    if (address >= range.address && address - range.address < range.size &&
        size <= range.size - (address - range.address)) {
      return true;
    }
  }
  return false;
}

inline bool overlaps(uint64_t address_a, uint64_t size_a, uint64_t address_b,
                     uint64_t size_b) {
  // All callers validate the ranges before adding their lengths.
  return address_a < address_b + size_b && address_b < address_a + size_a;
}

// Validate every input before producing any device-visible writes. The two
// timestamps, flushes and completion match h2d_raw_ce_probe.cpp at its pinned
// experimental baseline; only the CPU-side checking/splitting is new.
inline std::vector<Copy> prepare_copies(
    const std::vector<uint64_t>& sources,
    const std::vector<uint64_t>& destinations,
    const std::vector<uint64_t>& sizes,
    const std::vector<Range>* source_ranges = nullptr,
    const std::vector<Range>* destination_ranges = nullptr) {
  require(!sources.empty(), "An empty batch must not be submitted");
  require(
      sources.size() == destinations.size() && sources.size() == sizes.size(),
      "Source, destination and size arrays must have equal lengths");
  require(sources.size() <= kMaxCopies, "Batch exceeds the copy count limit");
  std::vector<std::pair<uint64_t, uint64_t>> destination_intervals;
  uint64_t count = 0;
  for (size_t i = 0; i < sizes.size(); ++i) {
    checked_end(sources[i], sizes[i]);
    uint64_t end = checked_end(destinations[i], sizes[i]);
    if (source_ranges) {
      require(contains(*source_ranges, sources[i], sizes[i]),
              "Source copy extends outside a registered source range");
    }
    if (destination_ranges) {
      require(
          contains(*destination_ranges, destinations[i], sizes[i]),
          "Destination copy extends outside a registered destination range");
    }
    // (size - 1) / max + 1 avoids overflow from rounding up.
    uint64_t parts = (sizes[i] - 1) / kMaxCopyBytes + 1;
    require(parts <= kMaxCopies - count,
            "Split batch exceeds the copy count limit");
    count += parts;
    destination_intervals.emplace_back(destinations[i], end);
  }
  std::sort(destination_intervals.begin(), destination_intervals.end());
  for (size_t i = 1; i < destination_intervals.size(); ++i) {
    require(
        destination_intervals[i - 1].second <= destination_intervals[i].first,
        "Pipelined destination ranges must not overlap");
  }
  // Even without allocation metadata, reject address-visible dependencies.
  // A source may overlap another source, but never any destination.
  for (size_t i = 0; i < sources.size(); ++i) {
    auto end = sources[i] + sizes[i];
    auto next = std::lower_bound(destination_intervals.begin(),
                                 destination_intervals.end(),
                                 std::make_pair(end, uint64_t(0)));
    if (next != destination_intervals.begin()) {
      require(std::prev(next)->second <= sources[i],
              "Pipelined copies must not have source/destination dependencies");
    }
  }
  std::vector<Copy> copies;
  copies.reserve(count);
  for (size_t i = 0; i < sizes.size(); ++i) {
    uint64_t offset = 0;
    while (offset < sizes[i]) {
      uint32_t bytes =
          static_cast<uint32_t>(std::min(sizes[i] - offset, kMaxCopyBytes));
      copies.push_back({sources[i] + offset, destinations[i] + offset, bytes});
      offset += bytes;
    }
  }
  return copies;
}

inline uint32_t method(uint32_t reg, uint32_t count) {
  return (2U << 28) | (count << 16) | (4U << 13) | (reg >> 2);
}

inline void append_semaphore(std::vector<uint32_t>& words, uint64_t address,
                             uint32_t value, bool timestamp) {
  words.insert(words.end(),
               {method(0x240, 3), static_cast<uint32_t>(address >> 32),
                static_cast<uint32_t>(address), value, method(0x300, 1),
                4U | ((timestamp ? 2U : 1U) << 3)});
}

inline std::vector<uint32_t> encode_copies(const std::vector<Copy>& copies,
                                           uint64_t signal_gpu,
                                           uint32_t sequence,
                                           uint64_t command_capacity) {
  require(!copies.empty() && copies.size() <= kMaxCopies,
          "Invalid data copy count");
  require(sequence != 0, "Completion sequence must be nonzero");
  checked_end(signal_gpu, 48);
  require(signal_gpu % 16 == 0, "Signal GPU address must be 16-byte aligned");
  const uint64_t words_count = 9 * uint64_t(copies.size()) + kControlWords;
  require(words_count < kMaxEntryWords,
          "Command batch exceeds a single GPFIFO entry");
  require(words_count * 4 <= command_capacity,
          "Command batch exceeds the command slot capacity");
  for (const auto& copy : copies) {
    require(!overlaps(copy.source, copy.size, signal_gpu, 48) &&
                !overlaps(copy.destination, copy.size, signal_gpu, 48),
            "Data ranges must not overlap the completion/timestamp signal");
  }
  std::vector<uint32_t> words;
  words.reserve(words_count);
  append_semaphore(words, signal_gpu, sequence, true);
  for (size_t i = 0; i < copies.size(); ++i) {
    const auto& copy = copies[i];
    words.insert(
        words.end(),
        {method(0x400, 4), static_cast<uint32_t>(copy.source >> 32),
         static_cast<uint32_t>(copy.source),
         static_cast<uint32_t>(copy.destination >> 32),
         static_cast<uint32_t>(copy.destination), method(0x418, 1), copy.size,
         method(0x300, 1), (1U << 7) | (1U << 8) | (i ? 1U : 2U)});
  }
  append_semaphore(words, signal_gpu + 16, sequence, true);
  append_semaphore(words, signal_gpu + 32, sequence, false);
  return words;
}

inline std::vector<uint32_t> encode_async_copies(
    const std::vector<Copy>& copies, uint64_t signal_gpu, uint32_t sequence,
    uint64_t command_capacity) {
  // Ampere HOST semaphore addresses have only 8 high bits, unlike CE data
  // addresses. Keep the complete signal slot below the 40-bit HOST limit.
  checked_end(signal_gpu, 64, kCommandAddressLimit);
  require(command_capacity >= 24, "No room for HOST acquire commands");
  const uint64_t gate_gpu = signal_gpu + 48;
  for (const auto& copy : copies) {
    require(!overlaps(copy.source, copy.size, gate_gpu, 4) &&
                !overlaps(copy.destination, copy.size, gate_gpu, 4),
            "Data ranges must not overlap the producer gate");
  }
  auto words =
      encode_copies(copies, signal_gpu, sequence, command_capacity - 24);
  require(words.size() + 6 < kMaxEntryWords,
          "Async command batch exceeds a single GPFIFO entry");
  // NVC56F: host subchannel 0; incrementing methods 0x5c through 0x6c.
  // OPERATION=ACQ_CIRC_GEQ (3), ACQUIRE_SWITCH_TSG=EN (bit 12), 32-bit payload.
  words.insert(
      words.begin(),
      {(2U << 28) | (5U << 16) | (0x5c >> 2), static_cast<uint32_t>(gate_gpu),
       static_cast<uint32_t>(gate_gpu >> 32), sequence, 0, 3U | (1U << 12)});
  return words;
}

}  // namespace runkv_ce
