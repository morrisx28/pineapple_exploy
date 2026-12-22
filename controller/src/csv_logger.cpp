#include "pineapple_exploy/csv_logger.hpp"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace pineapple_exploy {

namespace {

// Room for about 3 s of 500 Hz rows before append() has to allocate.
constexpr size_t kInitialReserve = size_t{1} << 20;

/// The writer is created by the control thread, so it inherits that thread's
/// SCHED_FIFO priority and CPU pin. Give both up: it must never compete with
/// the control loop.
void demoteThisThread(int avoid_cpu) {
  sched_param param{};
  pthread_setschedparam(pthread_self(), SCHED_OTHER, &param);
  if (avoid_cpu < 0) return;
  const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
  cpu_set_t set;
  CPU_ZERO(&set);
  for (long c = 0; c < cpus && c < CPU_SETSIZE; ++c) {
    if (c != avoid_cpu) CPU_SET(c, &set);
  }
  if (CPU_COUNT(&set) > 0) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

}  // namespace

CsvLogger::CsvLogger(const std::string& path, Options options) : options_(options) {
  file_ = std::fopen(path.c_str(), "w");
  if (file_ == nullptr) {
    throw std::runtime_error("cannot open log " + path + ": " + std::strerror(errno));
  }
  pending_.reserve(kInitialReserve);
  writer_ = std::thread([this] { run(); });
}

CsvLogger::~CsvLogger() { close(); }

void CsvLogger::append(std::string_view text) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (stop_ || pending_.size() + text.size() > options_.max_buffer_bytes) {
    ++dropped_;
    return;
  }
  pending_.append(text);
}

void CsvLogger::close() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stop_) return;
    stop_ = true;
  }
  wake_.notify_one();
  writer_.join();
  if (std::fclose(file_) != 0) {
    std::lock_guard<std::mutex> lock(mutex_);
    write_failed_ = true;
  }
  file_ = nullptr;
}

uint64_t CsvLogger::dropped() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return dropped_;
}

bool CsvLogger::ok() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return !write_failed_;
}

void CsvLogger::run() {
  demoteThisThread(options_.avoid_cpu);
  const auto period = std::chrono::duration<double>(options_.flush_period_s);
  std::string batch;
  batch.reserve(kInitialReserve);
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    wake_.wait_for(lock, period, [this] { return stop_; });
    // Swapping hands the control thread an empty buffer that keeps its capacity.
    pending_.swap(batch);
    const bool stopping = stop_;
    lock.unlock();
    bool failed = false;
    if (!batch.empty()) {
      failed = std::fwrite(batch.data(), 1, batch.size(), file_) != batch.size() ||
               std::fflush(file_) != 0;
      batch.clear();
    }
    lock.lock();
    if (failed) write_failed_ = true;
    if (stopping) return;
  }
}

}  // namespace pineapple_exploy
