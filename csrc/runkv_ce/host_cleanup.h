// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <stdexcept>

namespace runkv_ce {

struct HostCleanupState {
  bool retained_context = false;
  bool registered = false;
  bool cleanup_failed = false;
};

// Operations throw on failure. Keeping this protocol independent of CUDA lets
// CPU tests verify that driver failures never release the backing page owners.
template <typename Operations>
void close_host_registration(HostCleanupState& state, Operations& operations) {
  if (state.cleanup_failed) {
    throw std::runtime_error(
        "CUDA host registration cleanup previously failed; resources retained");
  }
  bool pushed = false;
  try {
    if (operations.has_context()) {
      operations.push_context();
      pushed = true;
    }
    if (state.registered) {
      operations.synchronize();
      operations.unregister_host();
      state.registered = false;
    }
    if (pushed) {
      // A failed pop leaves the context stack uncertain; never retry it.
      pushed = false;
      operations.pop_context();
    }
    if (state.retained_context) {
      operations.release_context();
      state.retained_context = false;
    }
    operations.release_owners();
  } catch (...) {
    state.cleanup_failed = true;
    if (pushed) {
      try {
        operations.pop_context();
      } catch (...) {
        // Preserve the original failure and all remaining resources.
      }
    }
    throw;
  }
}

template <typename Owner>
void close_exclusive_host_mapping(std::shared_ptr<Owner>& owner) {
  if (!owner) return;
  if (owner.use_count() != 1) {
    throw std::runtime_error(
        "CUDA host registration is still owned by an async queue; release "
        "retired tickets and queues before closing the mapping");
  }
  owner->close();  // On failure the wrapper must continue owning the pages.
  owner.reset();
}

}  // namespace runkv_ce
