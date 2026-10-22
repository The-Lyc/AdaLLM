// SPDX-License-Identifier: Apache-2.0
// Included only by bindings.cpp after its CUDA, queue and encoder helpers.
#pragma once

#include "host_cleanup.h"

namespace runkv_ce {

struct CudaHostOwner : HostCleanupState {
  CUcontext context = nullptr;
  CUdevice device = 0;
  uint64_t host_address = 0;
  CUdeviceptr cuda_address = 0;
  uint64_t nbytes = 0;
  py::list* owners = nullptr;

  void close() {
    struct Operations {
      CudaHostOwner& owner;
      bool has_context() const { return owner.context != nullptr; }
      void push_context() {
        check_cuda(cuCtxPushCurrent(owner.context), "cuCtxPushCurrent");
      }
      void synchronize() {
        check_cuda(cuCtxSynchronize(), "cuCtxSynchronize(host registration)");
      }
      void unregister_host() {
        check_cuda(cuMemHostUnregister(
                       reinterpret_cast<void*>(owner.host_address)),
                   "cuMemHostUnregister");
      }
      void pop_context() {
        CUcontext ignored;
        check_cuda(cuCtxPopCurrent(&ignored), "cuCtxPopCurrent");
      }
      void release_context() {
        check_cuda(cuDevicePrimaryCtxRelease(owner.device),
                   "cuDevicePrimaryCtxRelease");
        owner.context = nullptr;
      }
      void release_owners() {
        if (owner.owners) {
          py::gil_scoped_acquire acquire;
          delete owner.owners;
          owner.owners = nullptr;
        }
      }
    } operations{*this};
    close_host_registration(*this, operations);
  }

  ~CudaHostOwner() noexcept {
    // Explicit close propagates failures to Python before it unmaps NVK pages.
    // Destruction is only a fallback. A failed attempt permanently retains the
    // raw Python owner list, registration and context until worker exit.
    try {
      close();
    } catch (const std::exception& error) {
      std::fprintf(stderr,
                   "runkv_ce: retaining CUDA host registration resources: %s\n",
                   error.what());
    } catch (...) {
      std::fprintf(stderr,
                   "runkv_ce: retaining CUDA host registration resources after "
                   "unknown cleanup failure\n");
    }
  }
};

class CudaHostMapping {
 public:
  CudaHostMapping(uint64_t host_address, uint64_t nbytes, int device_index,
                  py::list owners) {
    const uint64_t page_size = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
    require(page_size > 0 && host_address && host_address % page_size == 0 &&
                nbytes > 0 && nbytes % page_size == 0 &&
                nbytes <= UINT64_MAX - host_address,
            "CUDA host registration requires a whole page-aligned range");
    require(device_index >= 0 && device_index <= INT16_MAX,
            "Invalid CUDA device index");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
    C10_CUDA_CHECK(cudaFree(nullptr));
    auto owner = std::make_shared<CudaHostOwner>();
    owner->owners = new py::list(std::move(owners));
    owner->host_address = host_address;
    owner->nbytes = nbytes;
    check_cuda(cuDeviceGet(&owner->device, device_index), "cuDeviceGet");
    CUcontext current = nullptr;
    check_cuda(cuCtxGetCurrent(&current), "cuCtxGetCurrent");
    check_cuda(cuDevicePrimaryCtxRetain(&owner->context, owner->device),
               "cuDevicePrimaryCtxRetain");
    owner->retained_context = true;
    require(current == owner->context,
            "CUDA host registration requires PyTorch's primary CUDA context");
    check_cuda(cuMemHostRegister(reinterpret_cast<void*>(host_address), nbytes,
                                 CU_MEMHOSTREGISTER_DEVICEMAP),
               "cuMemHostRegister");
    owner->registered = true;
    check_cuda(
        cuMemHostGetDevicePointer(&owner->cuda_address,
                                  reinterpret_cast<void*>(host_address), 0),
        "cuMemHostGetDevicePointer");
    owner_ = std::move(owner);
  }
  std::shared_ptr<CudaHostOwner> owner() const {
    if (!owner_) throw std::runtime_error("CUDA host registration is closed");
    return owner_;
  }
  uint64_t device_address() const { return owner()->cuda_address; }
  uint64_t host_address() const { return owner()->host_address; }
  uint64_t nbytes() const { return owner()->nbytes; }
  void close() { close_exclusive_host_mapping(owner_); }

 private:
  std::shared_ptr<CudaHostOwner> owner_;
};

struct AsyncState {
  uint32_t generation = 0;
  uint32_t gate = 0;
  uint32_t done = 0;
  bool raw_done = false;
  bool retired = false;
  CopyMetrics metrics = {};
  std::chrono::steady_clock::time_point started;
};

class AsyncCeQueue : public std::enable_shared_from_this<AsyncCeQueue> {
 public:
  AsyncCeQueue(
      py::dict descriptor,
      const std::vector<std::pair<uint64_t, uint64_t>>& source_ranges,
      const std::vector<std::pair<uint64_t, uint64_t>>& destination_ranges,
      py::list owners, int device_index)
      : owners_(std::move(owners)), device_index_(device_index) {
#define ASYNC_FIELD(name) q_.name = descriptor[#name].cast<decltype(q_.name)>()
    ASYNC_FIELD(ring_cpu);
    ASYNC_FIELD(gpput_cpu);
    ASYNC_FIELD(gpget_cpu);
    ASYNC_FIELD(doorbell_cpu);
    ASYNC_FIELD(put_cpu);
    ASYNC_FIELD(cmd_cpu);
    ASYNC_FIELD(cmd_gpu);
    ASYNC_FIELD(signal_cpu);
    ASYNC_FIELD(signal_gpu);
    ASYNC_FIELD(entries);
    ASYNC_FIELD(token);
    ASYNC_FIELD(cmd_capacity);
#undef ASYNC_FIELD
    load_error_descriptor(descriptor, q_);
    for (auto [address, size] : source_ranges) {
      checked_end(address, size);
      source_ranges_.push_back({address, size});
    }
    for (auto [address, size] : destination_ranges) {
      checked_end(address, size);
      destination_ranges_.push_back({address, size});
    }
    require(!source_ranges_.empty() && !destination_ranges_.empty(),
            "Queue requires registered source and destination ranges");
    require(q_.entries >= 2, "GPFIFO requires at least two ring entries");
    for (auto [address, alignment] :
         std::vector<std::pair<uint64_t, uint64_t>>{{q_.ring_cpu, 8},
                                                    {q_.gpput_cpu, 4},
                                                    {q_.gpget_cpu, 4},
                                                    {q_.doorbell_cpu, 4},
                                                    {q_.put_cpu, 8},
                                                    {q_.cmd_cpu, 4},
                                                    {q_.signal_cpu, 16}}) {
      require(address && address % alignment == 0,
              "Queue CPU pointer is null or incorrectly aligned");
    }
    require(!q_.error_status_cpu || q_.error_status_cpu % 4 == 0,
            "Channel status pointer must be word-aligned");
    checked_end(q_.cmd_gpu, q_.cmd_capacity, kCommandAddressLimit);
    checked_end(q_.signal_gpu, 64, kCommandAddressLimit);
    require(q_.cmd_gpu % 4 == 0 && q_.signal_gpu % 16 == 0,
            "Command/signal GPU address is incorrectly aligned");
    require(device_index >= 0 && device_index <= INT16_MAX,
            "Invalid CUDA device index");
    // Keep the registration alive, and reject explicit close until all queues
    // and native tickets referencing this owner have been released.
    for (py::handle owner : owners_) {
      if (py::isinstance<CudaHostMapping>(owner)) {
        auto mapping = owner.cast<CudaHostMapping&>().owner();
        if (q_.signal_cpu >= mapping->host_address &&
            q_.signal_cpu - mapping->host_address <= mapping->nbytes &&
            64 <= mapping->nbytes - (q_.signal_cpu - mapping->host_address)) {
          signal_owner_ = std::move(mapping);
        }
      }
      if (py::isinstance<StagingAllocation>(owner)) {
        tensor_owners_.push_back(owner.cast<StagingAllocation&>().tensor());
      }
    }
    require(signal_owner_ != nullptr,
            "owners must directly include the CUDA registration of this signal "
            "slot");
    require(signal_owner_->device == device_index,
            "Signal CUDA registration belongs to a different device");
    context_ = signal_owner_->context;
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
    check_cuda(cuEventCreate(&retirement_, CU_EVENT_DISABLE_TIMING),
               "cuEventCreate");
  }

  ~AsyncCeQueue() {
    // In-flight queues retain themselves. Therefore this event is unused or
    // retired whenever normal destruction is possible.
    if (retirement_) {
      CUcontext ignored;
      if (cuCtxPushCurrent(context_) == CUDA_SUCCESS) {
        cuEventDestroy(retirement_);
        cuCtxPopCurrent(&ignored);
      }
    }
  }

  bool poisoned() const { return poisoned_; }

  void poison(const std::string& reason) {
    std::lock_guard<std::mutex> lock(mutex_);
    poisoned_ = true;
    failure_ = reason;
    self_reference_ = shared_from_this();
  }

  std::shared_ptr<AsyncState> enqueue(const std::vector<uint64_t>& sources,
                                      const std::vector<uint64_t>& destinations,
                                      const std::vector<uint64_t>& sizes,
                                      uint64_t stream_pointer,
                                      uint32_t generation, uint64_t gate_cuda,
                                      uint64_t done_cuda) {
    std::lock_guard<std::mutex> lock(mutex_);
    check_healthy();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index_));
    if (active_ && !active_->retired) query_locked(active_);
    require(!active_ || active_->retired,
            "Command/signal slot is busy until CUDA retirement");
    const auto start = Clock::now();
    require(generation > last_generation_,
            "Generation must increase without wrapping; drain and recreate "
            "before reset");
    const uint64_t signal_cuda = signal_owner_->cuda_address +
                                 (q_.signal_cpu - signal_owner_->host_address);
    require(gate_cuda == signal_cuda + 48 && done_cuda == signal_cuda + 32,
            "CUDA gate/done pointers do not match this registered signal slot");
    uint32_t gate = *reinterpret_cast<volatile uint32_t*>(q_.signal_cpu + 48);
    uint32_t done = *reinterpret_cast<volatile uint32_t*>(q_.signal_cpu + 32);
    require(
        generation > gate && generation > done &&
            generation - gate <= INT32_MAX && generation - done <= INT32_MAX,
        "Generation must be an unsatisfied cyclic-GEQ target for both signals");
    auto copies = prepare_copies(sources, destinations, sizes, &source_ranges_,
                                 &destination_ranges_);
    for (const auto& copy : copies) {
      require(!overlaps(copy.source, copy.size, q_.cmd_gpu, q_.cmd_capacity) &&
                  !overlaps(copy.destination, copy.size, q_.cmd_gpu,
                            q_.cmd_capacity),
              "Data ranges must not overlap the command slot");
    }
    auto words =
        encode_async_copies(copies, q_.signal_gpu, generation, q_.cmd_capacity);
    checked_end(q_.cmd_gpu, words.size() * 4, kCommandAddressLimit);
    auto put = reinterpret_cast<uint64_t*>(q_.put_cpu);
    const uint64_t producer = checked_ring_producer(q_);
    if (auto error = read_channel_error(q_); error.failed()) {
      poisoned_ = true;
      failure_ = "raw channel error before enqueue: " + error.describe();
      self_reference_ = shared_from_this();
      check_healthy();
    }
    CUstream stream = reinterpret_cast<CUstream>(stream_pointer);
    CUcontext stream_context = nullptr;
    if (stream_pointer) {
      check_cuda(cuStreamGetCtx(stream, &stream_context), "cuStreamGetCtx");
    } else {
      check_cuda(cuCtxGetCurrent(&stream_context), "cuCtxGetCurrent");
    }
    require(stream_context == context_,
            "CUDA stream belongs to a different context");
    auto state = std::make_shared<AsyncState>();
    state->generation = generation;
    state->started = start;
    state->metrics.command_bytes = words.size() * 4;
    state->metrics.data_copies = copies.size();
    state->metrics.doorbells = 1;
    std::memcpy(reinterpret_cast<void*>(q_.cmd_cpu), words.data(),
                words.size() * 4);
    _mm_mfence();
    const auto built = Clock::now();
    state->metrics.build_us = micros(built - start);
    // Everything which can reject the batch without mutations is above this
    // boundary. After it, any failure is fatal and retains all resources.
    active_ = state;
    self_reference_ = shared_from_this();
    last_generation_ = generation;
    try {
      check_cuda(cuStreamWriteValue32(stream, gate_cuda, generation,
                                      CU_STREAM_WRITE_VALUE_DEFAULT),
                 "cuStreamWriteValue32(gate)");
      auto ring = reinterpret_cast<volatile uint64_t*>(q_.ring_cpu);
      ring[producer % q_.entries] =
          q_.cmd_gpu | (uint64_t(words.size()) << 42) | (1ULL << 41);
      *put = producer + 1;
      _mm_sfence();
      *reinterpret_cast<volatile uint32_t*>(q_.gpput_cpu) =
          (producer + 1) % q_.entries;
      _mm_sfence();
      *reinterpret_cast<volatile uint32_t*>(q_.doorbell_cpu) = q_.token;
      _mm_sfence();
      check_cuda(cuStreamWaitValue32(stream, done_cuda, generation,
                                     CU_STREAM_WAIT_VALUE_GEQ),
                 "cuStreamWaitValue32(done)");
      check_cuda(cuEventRecord(retirement_, stream),
                 "cuEventRecord(retirement)");
    } catch (const std::exception& error) {
      poisoned_ = true;
      failure_ = error.what();
      throw;
    }
    const auto submitted = Clock::now();
    state->metrics.publish_us = micros(submitted - built);
    state->metrics.submit_us = micros(submitted - start);
    return state;
  }

  void query(const std::shared_ptr<AsyncState>& state) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (state->retired) return;
    check_healthy();
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index_));
    query_locked(state);
  }

 private:
  using Clock = std::chrono::steady_clock;
  static double micros(Clock::duration duration) {
    return std::chrono::duration<double, std::micro>(duration).count();
  }
  void check_healthy() const {
    if (poisoned_)
      throw std::runtime_error("Async CE queue is poisoned: " + failure_);
  }
  void query_locked(const std::shared_ptr<AsyncState>& state) {
    require(state == active_,
            "Ticket does not identify the active slot generation");
    if (auto error = read_channel_error(q_); error.failed()) {
      poisoned_ = true;
      failure_ = "raw channel reported an error: " + error.describe();
      check_healthy();
    }
    state->gate = *reinterpret_cast<volatile uint32_t*>(q_.signal_cpu + 48);
    state->done = *reinterpret_cast<volatile uint32_t*>(q_.signal_cpu + 32);
    state->raw_done = state->done == state->generation;
    CUresult status = cuEventQuery(retirement_);
    if (status != CUDA_SUCCESS && status != CUDA_ERROR_NOT_READY) {
      poisoned_ = true;
      failure_ = "CUDA retirement event failed";
      check_cuda(status, "cuEventQuery(retirement)");
    }
    if (state->raw_done) {
      _mm_mfence();
      uint64_t start = *reinterpret_cast<volatile uint64_t*>(q_.signal_cpu + 8);
      uint64_t end = *reinterpret_cast<volatile uint64_t*>(q_.signal_cpu + 24);
      state->metrics.gpu_us = end > start ? (end - start) / 1e3 : 0.0;
    }
    if (status == CUDA_SUCCESS && state->raw_done) {
      state->retired = true;
      state->metrics.total_us = micros(Clock::now() - state->started);
      self_reference_.reset();
    }
  }
  QueueDescriptor q_ = {};
  std::vector<Range> source_ranges_, destination_ranges_;
  py::list owners_;
  std::vector<at::Tensor> tensor_owners_;
  std::shared_ptr<CudaHostOwner> signal_owner_;
  int device_index_;
  CUcontext context_ = nullptr;
  CUevent retirement_ = nullptr;
  std::mutex mutex_;
  std::atomic<bool> poisoned_{false};
  std::string failure_;
  uint32_t last_generation_ = 0;
  std::shared_ptr<AsyncState> active_;
  std::shared_ptr<AsyncCeQueue> self_reference_;
};

class AsyncCeTicket {
 public:
  AsyncCeTicket(std::shared_ptr<AsyncCeQueue> queue,
                std::shared_ptr<AsyncState> state)
      : queue_(std::move(queue)), state_(std::move(state)) {}
  uint32_t generation() const { return state_->generation; }
  py::dict query() {
    queue_->query(state_);
    const auto& metrics = state_->metrics;
    return py::dict(
        "raw_done"_a = state_->raw_done, "retired"_a = state_->retired,
        "generation"_a = state_->generation, "gate"_a = state_->gate,
        "done"_a = state_->done,
        "metrics"_a = py::dict(
            "build_us"_a = metrics.build_us,
            "publish_us"_a = metrics.publish_us,
            "submit_us"_a = metrics.submit_us, "total_us"_a = metrics.total_us,
            "gpu_us"_a = metrics.gpu_us, "doorbells"_a = metrics.doorbells,
            "command_bytes"_a = metrics.command_bytes,
            "data_copies"_a = metrics.data_copies));
  }

 private:
  std::shared_ptr<AsyncCeQueue> queue_;
  std::shared_ptr<AsyncState> state_;
};

inline void bind_async(py::module_& module) {
  py::class_<CudaHostMapping, std::shared_ptr<CudaHostMapping>>(
      module, "CudaHostMapping")
      .def_property_readonly("device_address", &CudaHostMapping::device_address)
      .def_property_readonly("host_address", &CudaHostMapping::host_address)
      .def_property_readonly("nbytes", &CudaHostMapping::nbytes)
      .def("close", &CudaHostMapping::close,
           "Drain and unregister CUDA access. Release retired tickets and "
           "queues first. Failures retain the registration and backing pages.");
  module.def(
      "register_cuda_host",
      [](uint64_t host_ptr, uint64_t nbytes, int device, py::list owners) {
        return std::make_shared<CudaHostMapping>(host_ptr, nbytes, device,
                                                 std::move(owners));
      },
      py::arg("host_ptr"), py::arg("nbytes"), py::arg("device") = 0,
      py::arg("owners") = py::list());
  py::class_<AsyncCeQueue, std::shared_ptr<AsyncCeQueue>>(module,
                                                          "AsyncCeQueue")
      .def(py::init<py::dict, const std::vector<std::pair<uint64_t, uint64_t>>&,
                    const std::vector<std::pair<uint64_t, uint64_t>>&, py::list,
                    int>(),
           py::arg("descriptor"), py::arg("source_ranges"),
           py::arg("destination_ranges"), py::arg("owners"),
           py::arg("device") = 0)
      .def_property_readonly("poisoned", &AsyncCeQueue::poisoned)
      .def("poison", &AsyncCeQueue::poison, py::arg("reason"));
  py::class_<AsyncCeTicket, std::shared_ptr<AsyncCeTicket>>(module,
                                                            "AsyncCeTicket")
      .def_property_readonly("generation", &AsyncCeTicket::generation)
      .def("query", &AsyncCeTicket::query);
  module.def(
      "enqueue_async",
      [](std::shared_ptr<AsyncCeQueue> queue,
         const std::vector<uint64_t>& sources,
         const std::vector<uint64_t>& destinations,
         const std::vector<uint64_t>& sizes, uint64_t stream_ptr,
         uint32_t generation, uint64_t gate_cuda, uint64_t done_cuda) {
        std::shared_ptr<AsyncState> state;
        {
          py::gil_scoped_release release;
          state = queue->enqueue(sources, destinations, sizes, stream_ptr,
                                 generation, gate_cuda, done_cuda);
        }
        return std::make_shared<AsyncCeTicket>(std::move(queue),
                                               std::move(state));
      },
      py::arg("queue"), py::arg("srcs"), py::arg("dsts"), py::arg("sizes"),
      py::arg("stream_ptr"), py::arg("generation"), py::arg("gate_cuda"),
      py::arg("done_cuda"));
  module.def(
      "encode_async_copy_batch",
      [](const std::vector<uint64_t>& sources,
         const std::vector<uint64_t>& destinations,
         const std::vector<uint64_t>& sizes, uint64_t signal_gpu,
         uint32_t sequence, uint64_t cmd_capacity) {
        return encode_async_copies(prepare_copies(sources, destinations, sizes),
                                   signal_gpu, sequence, cmd_capacity);
      },
      py::arg("srcs"), py::arg("dsts"), py::arg("sizes"), py::arg("signal_gpu"),
      py::arg("sequence"), py::arg("cmd_capacity"));
}

}  // namespace runkv_ce
