#ifndef TIEGCM_CORE_PHASE_TIMING_H_
#define TIEGCM_CORE_PHASE_TIMING_H_

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

namespace tiegcm {

// 分段计时的公共量尺。口径与 dynamics_step 的 [dyn] 一致：只有
// TIEGCM_PHASE_TIMING=1 才读时钟，进程退出时每个进程打一行「每次调用的均值」
// （一物理步 = 一次调用）。关掉时每个段边界只剩一次可预测的分支，热路径不读
// clock、不写 stderr。
//
// 用法：在函数所在地放一个文件作用域的静态实例，段边界调 Restart/Mark，整段
// 结束调 Finish。槽位用 names 的下标，写错下标会在构造之后的第一次 Mark 就
// 越界，所以名字表要和维护者一起改。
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

  // 重新开始计时（一段的起点）。
  void Restart() {
    if (on_) {
      mark_ = std::chrono::steady_clock::now();
    }
  }

  // 结束 slot 这一段，并把锚点推到此刻。
  void Mark(const int slot) {
    if (!on_) {
      return;
    }
    const auto now = std::chrono::steady_clock::now();
    acc_[static_cast<std::size_t>(slot)] +=
        std::chrono::duration<double>(now - mark_).count();
    mark_ = now;
  }

  // 一次调用结束；打印的是 acc/calls，所以只在完整的一段外面调一次。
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
