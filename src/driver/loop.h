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

// Clock and two histories used by the advance.F main loop. When nstep is 0, only echoes the source fields.
// start_year/start_day/calendar_advance are only used to convert ModelTime.time.year via
// CalendarOf (§7-13); time.day stays unwrapped and grid/iter are untouched.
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

// Null callbacks are skipped. For istep>=1 the order matches advance:
// prepare (lower boundary), potential, dynamics, dynamo, write from itc when due,
// swap itp/itc, then fill halos for the new itp.
// Step 0 only echoes the source fields from itp.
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

// Records of written steps. state is swapped inside the loop; on failure, stops at the failing step without swapping.
[[nodiscard]] std::expected<std::vector<StepRecord>, std::string> RunTimeLoop(
    const TimeLoop& loop, State* state, const LoopHooks& hooks);

}  // namespace tiegcm

#endif  // TIEGCM_DRIVER_LOOP_H_
