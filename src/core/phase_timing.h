#ifndef TIEGCM_CORE_PHASE_TIMING_H_
#define TIEGCM_CORE_PHASE_TIMING_H_

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

namespace tiegcm {

// Shared harness for phased timing. Convention matches dynamics_step's [dyn]:
// clocks are only read when TIEGCM_PHASE_TIMING=1, and on exit each rank prints
// one line of per-call means (one physical step = one call). When disabled, each
// phase boundary is just a predictable branch; hot paths neither read clocks nor write stderr.
//
// Usage: place a file-scope static instance in the function's translation unit,
// call Restart/Mark at phase boundaries, and Finish at the end of the full block.
// Slots index into names; a wrong index goes out of bounds on the first Mark after
// construction, so keep the names table updated alongside callers.
class PhaseProbe {
 public:
  PhaseProbe(const char* label, std::initializer_list<const char*> names)
      : label_(label),
        names_(names.begin(), names.end()),
        acc_(names_.size(), 0.0),
        on_([] {
          const char* e = std::getenv("TIEGCM_PHASE_TIMING");
          return e != nullptr && e[0] == '1';
        }()) {}

  ~PhaseProbe() {
    if (!on_ || calls_ == 0) {
      return;
    }
    std::fprintf(stderr, "[%s avg]", label_);
    for (std::size_t s = 0; s < names_.size(); ++s) {
      std::fprintf(stderr, " %s %.4f", names_[s], acc_[s] / calls_);
    }
    std::fprintf(stderr, " (n=%d)\n", calls_);
  }

  // Restart timing (start of a block).
  void Restart() {
    if (on_) {
      mark_ = std::chrono::steady_clock::now();
    }
  }

  // End the phase for slot and advance the anchor to now.
  void Mark(const int slot) {
    if (!on_) {
      return;
    }
    const auto now = std::chrono::steady_clock::now();
    acc_[static_cast<std::size_t>(slot)] +=
        std::chrono::duration<double>(now - mark_).count();
    mark_ = now;
  }

  // End of one call; prints acc/calls, so call once outside the complete block.
  void Finish() {
    if (on_) {
      ++calls_;
    }
  }

  [[nodiscard]] bool on() const { return on_; }

 private:
  const char* label_;
  std::vector<const char*> names_;
  std::vector<double> acc_;
  bool on_;
  std::chrono::steady_clock::time_point mark_{};
  int calls_ = 0;
};

}  // namespace tiegcm

#endif  // TIEGCM_CORE_PHASE_TIMING_H_
