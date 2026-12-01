#ifndef TIEGCM_DRIVER_LOOP_H_
#define TIEGCM_DRIVER_LOOP_H_

#include <cstdint>
#include <expected>
#include <functional>
#include <string>
#include <vector>

#include "history.h"
#include "state.h"

namespace tiegcm {

// advance.F 主循环用到的时钟和两条历史。nstep 为 0 时只回显源场。
// start_year/start_day/calendar_advance 只用于把 ModelTime.time.year 按
// CalendarOf 折算（§7-13）；time.day 保持 unwrapped，落格/iter 不动。
struct TimeLoop {
  ModelTime start;
  int start_year = 0;
  int start_day = 1;
  int calendar_advance = 0;
  int step_seconds = 0;
  std::int64_t nstep = 0;
  HistorySpec primary;
  HistorySpec secondary;
  bool echo_source = true;
};

// 空回调跳过。istep>=1 的顺序与 advance 一致：
// 准备（下边界）、电位、动力学、发电机、到点则从 itc 写历史、
// 交换 itp/itc、再填新的 itp 晕区。
// 第 0 步只从 itp 回显源场。
struct LoopHooks {
  std::function<std::expected<void, std::string>(int istep, ModelTime time)>
      prepare;
  std::function<std::expected<void, std::string>(int istep, ModelTime time,
                                                 State* state)>
      potential;
  std::function<std::expected<void, std::string>(int istep, ModelTime time,
                                                 State* state)>
      step;
  std::function<std::expected<void, std::string>(
      int istep, ModelTime time, int time_level, const WriteDecision& due,
      const State& state)>
      write;
  std::function<std::expected<void, std::string>(int istep, ModelTime time,
                                                 State* state)>
      dynamo;
  std::function<std::expected<void, std::string>(State* state)> halo;
};

struct StepRecord {
  int istep = 0;
  ModelTime time;
  bool primary = false;
  bool secondary = false;
};

// 写出时刻的记录。state 在循环内被交换；失败时停在出错的那一步，不再交换。
[[nodiscard]] std::expected<std::vector<StepRecord>, std::string> RunTimeLoop(
    const TimeLoop& loop, State* state, const LoopHooks& hooks);

}  // namespace tiegcm

#endif  // TIEGCM_DRIVER_LOOP_H_
