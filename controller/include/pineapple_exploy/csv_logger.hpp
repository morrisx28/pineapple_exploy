#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

namespace pineapple_exploy {

/// Writes text to a file from a background thread, so the control loop never
/// waits on the disk.
///
/// A write to the SD card can block for tens to hundreds of milliseconds while
/// the kernel writes back dirty pages (every 5 s by default). append() only
/// copies the text into a memory buffer under a short lock. The writer thread
/// takes the buffer every flush period and writes it with the lock released.
///
/// When the disk stalls for longer than max_buffer_bytes covers, whole appends
/// are dropped and counted rather than growing memory without bound.
class CsvLogger {
 public:
  struct Options {
    double flush_period_s{0.05};
    size_t max_buffer_bytes{size_t{64} << 20};
    /// CPU the writer thread stays off, such as the control thread's; -1 for none.
    int avoid_cpu{-1};
  };

  /// Opens (truncates) path and starts the writer. Throws std::runtime_error.
  CsvLogger(const std::string& path, Options options);
  ~CsvLogger();
  CsvLogger(const CsvLogger&) = delete;
  CsvLogger& operator=(const CsvLogger&) = delete;

  /// Queues text for the file. Never touches the disk.
  void append(std::string_view text);

  /// Writes everything queued, stops the writer and closes the file. Appends
  /// after close() are dropped. Safe to call more than once.
  void close();

  /// Appends that did not reach the file: the buffer was full or the logger closed.
  uint64_t dropped() const;
  /// False once a write to the file has failed.
  bool ok() const;

 private:
  void run();

  std::FILE* file_{nullptr};
  Options options_;
  mutable std::mutex mutex_;
  std::condition_variable wake_;
  std::string pending_;
  bool stop_{false};
  bool write_failed_{false};
  uint64_t dropped_{0};
  std::thread writer_;
};

}  // namespace pineapple_exploy
