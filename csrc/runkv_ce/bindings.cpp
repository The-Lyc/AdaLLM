// SPDX-License-Identifier: Apache-2.0
// Synchronous memory interop and the optional asynchronous stream bridge.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda.h>
#include <fcntl.h>
#include <immintrin.h>
#include <pybind11/stl.h>
#include <unistd.h>

#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>

#include "encoder.h"

namespace py = pybind11;
using namespace pybind11::literals;
namespace runkv_ce {

static void check_cuda(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name = nullptr;
  const char* reason = nullptr;
  cuGetErrorName(status, &name);
  cuGetErrorString(status, &reason);
  throw std::runtime_error(std::string(operation) + ": " +
                           (name ? name : "CUDA error") + " (" +
                           (reason ? reason : "no description") + ")");
}

struct VmmOwner {
  CUdevice device = 0;
  CUcontext context = nullptr;
  CUmemGenericAllocationHandle handle = 0;
  CUdeviceptr address = 0;
  size_t mapped_size = 0;
  int fd = -1;
  bool retained_context = false;
  bool mapped = false;
  bool exposed = false;

  ~VmmOwner() noexcept {
    // from_blob's deleter is not part of PyTorch's caching allocator. The async
    // backend drains raw work and all caller stream tails before releasing its
    // own tensors under the worker watchdog. External tensor views keep this
    // owner alive; their final deletion still conservatively drains CUDA. A
    // failure retains this VA/allocation and never releases live view storage.
    bool pushed = false;
    if (context) {
      if (cuCtxPushCurrent(context) != CUDA_SUCCESS) {
        std::fprintf(
            stderr,
            "runkv_ce: retaining VMM resources after context failure\n");
        return;
      }
      pushed = true;
    }
    if (exposed && cuCtxSynchronize() != CUDA_SUCCESS) {
      std::fprintf(
          stderr,
          "runkv_ce: retaining VMM resources after CUDA drain failure\n");
      CUcontext ignored;
      if (pushed) cuCtxPopCurrent(&ignored);
      return;
    }
    // If unmapping fails, keep the VA and allocation intact rather than
    // releasing memory which the driver may still consider mapped.
    if (mapped && cuMemUnmap(address, mapped_size) != CUDA_SUCCESS) {
      std::fprintf(stderr,
                   "runkv_ce: retaining VMM resources after unmap failure\n");
      CUcontext ignored;
      if (pushed) cuCtxPopCurrent(&ignored);
      return;
    }
    if (address) cuMemAddressFree(address, mapped_size);
    if (handle) cuMemRelease(handle);
    if (fd >= 0) ::close(fd);
    CUcontext ignored;
    if (pushed) cuCtxPopCurrent(&ignored);
    if (retained_context) cuDevicePrimaryCtxRelease(device);
  }
};

class StagingAllocation {
 public:
  StagingAllocation(uint64_t nbytes, int device_index)
      : nbytes_(nbytes), device_(device_index) {
    require(nbytes > 0 && nbytes <= uint64_t(INT64_MAX),
            "Staging allocation size must fit a positive int64");
    require(device_index >= 0 && device_index <= INT16_MAX,
            "Invalid CUDA device index");
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
    C10_CUDA_CHECK(
        cudaFree(nullptr));  // Materialize PyTorch's current context.
    auto owner = std::make_shared<VmmOwner>();
    check_cuda(cuDeviceGet(&owner->device, device_index), "cuDeviceGet");
    CUcontext current = nullptr;
    check_cuda(cuCtxGetCurrent(&current), "cuCtxGetCurrent");
    check_cuda(cuDevicePrimaryCtxRetain(&owner->context, owner->device),
               "cuDevicePrimaryCtxRetain");
    owner->retained_context = true;
    require(current == owner->context,
            "Stage-one VMM staging requires PyTorch's primary CUDA context");
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_index;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    size_t granularity = 0;
    check_cuda(cuMemGetAllocationGranularity(&granularity, &prop,
                                             CU_MEM_ALLOC_GRANULARITY_MINIMUM),
               "cuMemGetAllocationGranularity");
    require(granularity > 0 && nbytes <= std::numeric_limits<size_t>::max() -
                                             (granularity - 1),
            "Staging size overflows the allocation granularity");
    mapped_size_ = ((nbytes + granularity - 1) / granularity) * granularity;
    owner->mapped_size = mapped_size_;
    check_cuda(cuMemCreate(&owner->handle, mapped_size_, &prop, 0),
               "cuMemCreate");
    check_cuda(cuMemAddressReserve(&owner->address, mapped_size_, 0, 0, 0),
               "cuMemAddressReserve");
    check_cuda(cuMemMap(owner->address, mapped_size_, 0, owner->handle, 0),
               "cuMemMap");
    owner->mapped = true;
    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check_cuda(cuMemSetAccess(owner->address, mapped_size_, &access, 1),
               "cuMemSetAccess");
    check_cuda(cuMemExportToShareableHandle(
                   &owner->fd, owner->handle,
                   CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
               "cuMemExportToShareableHandle");
    if (::fcntl(owner->fd, F_SETFD, FD_CLOEXEC) < 0) {
      throw std::system_error(errno, std::generic_category(),
                              "fcntl(FD_CLOEXEC)");
    }
    tensor_ = at::from_blob(
        reinterpret_cast<void*>(owner->address), {static_cast<int64_t>(nbytes)},
        [owner](void*) {},
        at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device_index));
    owner->exposed = true;
    owner_ = std::move(owner);
  }

  at::Tensor tensor() const {
    if (!owner_) throw std::runtime_error("Staging allocation is closed");
    return tensor_;
  }
  uint64_t nbytes() const { return nbytes_; }
  uint64_t mapped_size() const { return mapped_size_; }
  int device() const { return device_; }
  bool closed() const { return !owner_; }
  int export_fd() const {
    if (!owner_) throw std::runtime_error("Staging allocation is closed");
    int duplicate = ::fcntl(owner_->fd, F_DUPFD_CLOEXEC, 0);
    if (duplicate < 0) {
      throw std::system_error(errno, std::generic_category(),
                              "fcntl(F_DUPFD_CLOEXEC)");
    }
    return duplicate;
  }
  void close() {
    tensor_ = at::Tensor();
    owner_.reset();
  }

 private:
  uint64_t nbytes_;
  uint64_t mapped_size_ = 0;
  int device_;
  std::shared_ptr<VmmOwner> owner_;
  at::Tensor tensor_;
};

struct QueueDescriptor {
  uint64_t ring_cpu, gpput_cpu, gpget_cpu, doorbell_cpu, put_cpu;
  uint64_t cmd_cpu, cmd_gpu, signal_cpu, signal_gpu;
  uint32_t entries, token;
  uint64_t cmd_capacity;
  // Optional caller-supplied pointer to a dedicated uint32 error status word.
  // Do not pass the start of an opaque RM notification structure here.
  uint64_t error_status_cpu = 0;
  // NvNotification index 0: info32@8, info16@12, uint16 status@14.
  uint64_t notifier_status_cpu = 0;
  uint64_t notifier_info32_cpu = 0;
};

struct ChannelError {
  uint32_t legacy_status = 0;
  uint16_t notifier_status = 0;
  uint32_t notifier_info32 = 0;
  bool failed() const { return legacy_status != 0 || notifier_status != 0; }
  std::string describe() const {
    std::ostringstream message;
    message << "notifier_status=0x" << std::hex << notifier_status
            << ", notifier_info32=0x" << notifier_info32 << ", legacy_status=0x"
            << legacy_status;
    return message.str();
  }
};

static void load_error_descriptor(const py::dict& descriptor,
                                  QueueDescriptor& q) {
  if (descriptor.contains("error_status_cpu"))
    q.error_status_cpu = descriptor["error_status_cpu"].cast<uint64_t>();
  if (descriptor.contains("notifier_status_cpu"))
    q.notifier_status_cpu = descriptor["notifier_status_cpu"].cast<uint64_t>();
  if (descriptor.contains("notifier_info32_cpu"))
    q.notifier_info32_cpu = descriptor["notifier_info32_cpu"].cast<uint64_t>();
  require(!q.error_status_cpu || q.error_status_cpu % 4 == 0,
          "Legacy channel status pointer must be word-aligned");
  require(bool(q.notifier_status_cpu) == bool(q.notifier_info32_cpu),
          "Notifier status and info32 pointers must be supplied together");
  if (q.notifier_status_cpu) {
    require(q.notifier_info32_cpu % 4 == 0 &&
                q.notifier_info32_cpu <= UINT64_MAX - 6 &&
                q.notifier_status_cpu == q.notifier_info32_cpu + 6,
            "Notifier pointers must address info32/status fields of one "
            "NvNotification");
  }
}

static ChannelError read_channel_error(const QueueDescriptor& q) {
  ChannelError error;
  if (q.error_status_cpu)
    error.legacy_status =
        *reinterpret_cast<volatile uint32_t*>(q.error_status_cpu);
  if (q.notifier_status_cpu) {
    error.notifier_status =
        *reinterpret_cast<volatile uint16_t*>(q.notifier_status_cpu);
    if (error.notifier_status) {
      // NVIDIA publishes status after info32. Serialize CPU loads before
      // capturing the diagnostic payload (method_notification.c).
      _mm_lfence();
      error.notifier_info32 =
          *reinterpret_cast<volatile uint32_t*>(q.notifier_info32_cpu);
    }
  }
  return error;
}

static uint64_t checked_ring_producer(const QueueDescriptor& q) {
  // AmpereAControlGPFifo::GPGet (USERD +0x88) is the read-only,
  // modulo-entry consumer offset; GPPut is at +0x8c (clc56f.h).
  // Reserve one sentinel entry, as uvm_channel.c does, so full and empty
  // cannot have identical GET/PUT offsets. The caller must serialize every
  // producer sharing this FIFO, including producers using another queue.
  const uint64_t producer = *reinterpret_cast<const uint64_t*>(q.put_cpu);
  require(producer != UINT64_MAX,
          "GPFIFO producer index exhausted; recreate the queue");
  const uint32_t consumer =
      *reinterpret_cast<volatile const uint32_t*>(q.gpget_cpu);
  require(consumer < q.entries, "GPFIFO consumer offset is outside the ring");
  require((producer + 1) % q.entries != consumer,
          "GPFIFO ring is full; wait for consumption before retrying");
  return producer;
}

struct CopyMetrics {
  double build_us, publish_us, submit_us, total_us, gpu_us;
  uint32_t doorbells, command_bytes, data_copies;
};

class RawCeQueue : public std::enable_shared_from_this<RawCeQueue> {
 public:
  RawCeQueue(
      py::dict descriptor,
      const std::vector<std::pair<uint64_t, uint64_t>>& source_ranges,
      const std::vector<std::pair<uint64_t, uint64_t>>& destination_ranges,
      py::list owners)
      : owners_(std::move(owners)) {
#define FIELD(name) q_.name = descriptor[#name].cast<decltype(q_.name)>()
    FIELD(ring_cpu);
    FIELD(gpput_cpu);
    FIELD(gpget_cpu);
    FIELD(doorbell_cpu);
    FIELD(put_cpu);
    FIELD(cmd_cpu);
    FIELD(cmd_gpu);
    FIELD(signal_cpu);
    FIELD(signal_gpu);
    FIELD(entries);
    FIELD(token);
    FIELD(cmd_capacity);
#undef FIELD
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
    check_cpu_address(q_.ring_cpu, 8);
    check_cpu_address(q_.put_cpu, 8);
    check_cpu_address(q_.gpput_cpu, 4);
    check_cpu_address(q_.gpget_cpu, 4);
    check_cpu_address(q_.doorbell_cpu, 4);
    check_cpu_address(q_.cmd_cpu, 4);
    check_cpu_address(q_.signal_cpu, 16);
    if (q_.error_status_cpu) check_cpu_address(q_.error_status_cpu, 4);
    checked_end(q_.cmd_gpu, q_.cmd_capacity, kCommandAddressLimit);
    require(q_.cmd_gpu % 4 == 0, "Command GPU address must be word-aligned");
    checked_end(q_.signal_gpu, 48);
    require(q_.signal_gpu % 16 == 0,
            "Signal GPU address must be 16-byte aligned");
    // Closing the Python staging wrapper must not discard the tensor owner that
    // an outstanding raw copy relies on. Retain tensors independently as well.
    for (py::handle owner : owners_) {
      if (py::isinstance<StagingAllocation>(owner)) {
        tensor_owners_.push_back(owner.cast<StagingAllocation&>().tensor());
      }
    }
  }

  bool poisoned() const { return poisoned_; }
  uint32_t last_sequence() const { return last_sequence_; }

  CopyMetrics copy(const std::vector<uint64_t>& sources,
                   const std::vector<uint64_t>& destinations,
                   const std::vector<uint64_t>& sizes, uint32_t sequence,
                   double timeout_s) {
    // The Python binding releases the GIL while waiting for this mutex and GPU.
    std::lock_guard<std::mutex> lock(mutex_);
    if (poisoned_)
      throw std::runtime_error(
          "Raw CE queue is poisoned; restart the probe process");
    const auto start = Clock::now();
    require(std::isfinite(timeout_s) && timeout_s > 0,
            "timeout_s must be positive and finite");
    require(sequence > last_sequence_,
            "Completion sequence must increase without wrapping in stage one");
    auto copies = prepare_copies(sources, destinations, sizes, &source_ranges_,
                                 &destination_ranges_);
    for (const auto& copy : copies) {
      require(!overlaps(copy.source, copy.size, q_.cmd_gpu, q_.cmd_capacity) &&
                  !overlaps(copy.destination, copy.size, q_.cmd_gpu,
                            q_.cmd_capacity),
              "Data ranges must not overlap the command slot");
    }
    auto words =
        encode_copies(copies, q_.signal_gpu, sequence, q_.cmd_capacity);
    checked_end(q_.cmd_gpu, words.size() * 4, kCommandAddressLimit);
    auto done = reinterpret_cast<volatile uint32_t*>(q_.signal_cpu + 32);
    require(*done != sequence,
            "Completion signal already contains this sequence");
    auto put = reinterpret_cast<uint64_t*>(q_.put_cpu);
    const uint64_t producer = checked_ring_producer(q_);
    if (auto error = read_channel_error(q_); error.failed()) {
      poisoned_ = true;
      throw std::runtime_error("Raw CE channel error before publication: " +
                               error.describe());
    }

    std::memcpy(reinterpret_cast<void*>(q_.cmd_cpu), words.data(),
                words.size() * 4);
    _mm_mfence();
    const auto built = Clock::now();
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
    const auto submitted = Clock::now();
    last_sequence_ = sequence;
    uint32_t spins = 0;
    while (*done != sequence) {
      _mm_pause();
      if ((++spins & 1023U) != 0) continue;
      if (auto error = read_channel_error(q_); error.failed()) {
        poisoned_ = true;
        throw std::runtime_error(
            "Raw CE channel failed after publication; resources retained: " +
            error.describe());
      }
      if (std::chrono::duration<double>(Clock::now() - submitted).count() >=
          timeout_s) {
        poisoned_ = true;
        throw std::runtime_error("Raw CE completion timed out for sequence " +
                                 std::to_string(sequence) +
                                 "; resources retained");
      }
      if ((spins & 65535U) == 0) std::this_thread::yield();
    }
    _mm_mfence();
    const auto end = Clock::now();
    if (auto error = read_channel_error(q_); error.failed()) {
      poisoned_ = true;
      throw std::runtime_error("Raw CE channel failed at completion: " +
                               error.describe());
    }
    const uint64_t gpu_start =
        *reinterpret_cast<volatile uint64_t*>(q_.signal_cpu + 8);
    const uint64_t gpu_end =
        *reinterpret_cast<volatile uint64_t*>(q_.signal_cpu + 24);
    if (!gpu_start || gpu_end <= gpu_start) {
      throw std::runtime_error("Raw CE completed with invalid GPU timestamps");
    }
    return {micros(built - start),
            micros(submitted - built),
            micros(submitted - start),
            micros(end - start),
            (gpu_end - gpu_start) / 1e3,
            1,
            static_cast<uint32_t>(words.size() * 4),
            static_cast<uint32_t>(copies.size())};
  }

 private:
  using Clock = std::chrono::steady_clock;
  static double micros(Clock::duration duration) {
    return std::chrono::duration<double, std::micro>(duration).count();
  }
  static void check_cpu_address(uint64_t address, uint64_t alignment) {
    require(address != 0 && address % alignment == 0,
            "Queue CPU pointer is null or incorrectly aligned");
  }
  QueueDescriptor q_ = {};
  std::vector<Range> source_ranges_, destination_ranges_;
  py::list owners_;
  std::vector<at::Tensor> tensor_owners_;
  std::mutex mutex_;
  std::atomic<bool> poisoned_{false};
  std::atomic<uint32_t> last_sequence_{0};
};

// Deliberately never destruct this quarantine, including during Python
// shutdown. A failed raw queue has no safe retirement proof. The supervising
// process must terminate this probe; OS/driver process teardown performs final
// cleanup.
static void quarantine(const std::shared_ptr<RawCeQueue>& queue) {
  static auto* queues = new std::vector<std::shared_ptr<RawCeQueue>>;
  if (std::find(queues->begin(), queues->end(), queue) == queues->end()) {
    queues->push_back(queue);
  }
}

}  // namespace runkv_ce

#include "async.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  using namespace runkv_ce;
  bind_async(module);
  module.doc() = "RunKV stage-one VMM/raw CE synchronous interop probe";
  module.def(
      "channel_error_snapshot",
      [](py::dict descriptor) {
        QueueDescriptor queue = {};
        load_error_descriptor(descriptor, queue);
        auto error = read_channel_error(queue);
        return py::dict("failed"_a = error.failed(),
                        "notifier_status"_a = error.notifier_status,
                        "notifier_info32"_a = error.notifier_info32,
                        "legacy_status"_a = error.legacy_status);
      },
      py::arg("descriptor"));
  py::class_<StagingAllocation, std::shared_ptr<StagingAllocation>>(
      module, "StagingAllocation")
      .def_property_readonly("tensor", &StagingAllocation::tensor)
      .def_property_readonly("nbytes", &StagingAllocation::nbytes)
      .def_property_readonly("mapped_size", &StagingAllocation::mapped_size)
      .def_property_readonly("device", &StagingAllocation::device)
      .def_property_readonly("closed", &StagingAllocation::closed)
      .def("export_fd", &StagingAllocation::export_fd,
           "Return a fresh CLOEXEC FD; the caller owns and must close it.")
      .def(
          "close", &StagingAllocation::close,
          "Drop this wrapper's references; tensor views retain the VMM owner.");
  module.def(
      "allocate_staging",
      [](uint64_t nbytes, int device) {
        return std::make_shared<StagingAllocation>(nbytes, device);
      },
      py::arg("nbytes"), py::arg("device") = 0);
  module.def(
      "cuda_device_uuid",
      [](int device_index) {
        check_cuda(cuInit(0), "cuInit");
        CUdevice device;
        CUuuid uuid;
        check_cuda(cuDeviceGet(&device, device_index), "cuDeviceGet");
        check_cuda(cuDeviceGetUuid(&uuid, device), "cuDeviceGetUuid");
        return py::bytes(uuid.bytes, sizeof(uuid.bytes));
      },
      py::arg("device") = 0);
  py::class_<RawCeQueue, std::shared_ptr<RawCeQueue>>(module, "RawCeQueue")
      .def(
          py::init<py::dict, const std::vector<std::pair<uint64_t, uint64_t>>&,
                   const std::vector<std::pair<uint64_t, uint64_t>>&,
                   py::list>(),
          py::arg("descriptor"), py::arg("source_ranges"),
          py::arg("destination_ranges"), py::arg("owners") = py::list(),
          "Wrap an exclusively owned, idle NVK copy queue. Retain all external "
          "allocation/channel owners. Calls complete synchronously before ring "
          "reuse.")
      .def_property_readonly("poisoned", &RawCeQueue::poisoned)
      .def_property_readonly("last_sequence", &RawCeQueue::last_sequence);
  module.def(
      "raw_ce_copy",
      [](const std::shared_ptr<RawCeQueue>& queue,
         const std::vector<uint64_t>& sources,
         const std::vector<uint64_t>& destinations,
         const std::vector<uint64_t>& sizes, uint32_t sequence,
         double timeout_s) {
        CopyMetrics metrics;
        try {
          py::gil_scoped_release release;
          metrics =
              queue->copy(sources, destinations, sizes, sequence, timeout_s);
        } catch (...) {
          if (queue->poisoned()) quarantine(queue);
          throw;
        }
        return py::dict(
            "build_us"_a = metrics.build_us,
            "publish_us"_a = metrics.publish_us,
            "submit_us"_a = metrics.submit_us, "total_us"_a = metrics.total_us,
            "gpu_us"_a = metrics.gpu_us, "doorbells"_a = metrics.doorbells,
            "command_bytes"_a = metrics.command_bytes,
            "data_copies"_a = metrics.data_copies);
      },
      py::arg("queue"), py::arg("srcs"), py::arg("dsts"), py::arg("sizes"),
      py::arg("sequence"), py::arg("timeout_s") = 2.0);
  module.def(
      "encode_copy_batch",
      [](const std::vector<uint64_t>& sources,
         const std::vector<uint64_t>& destinations,
         const std::vector<uint64_t>& sizes, uint64_t signal_gpu,
         uint32_t sequence, uint64_t cmd_capacity) {
        return encode_copies(prepare_copies(sources, destinations, sizes),
                             signal_gpu, sequence, cmd_capacity);
      },
      py::arg("srcs"), py::arg("dsts"), py::arg("sizes"), py::arg("signal_gpu"),
      py::arg("sequence"), py::arg("cmd_capacity"));
}
