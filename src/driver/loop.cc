#include "loop.h"

#include <string>
#include <utility>
#include <vector>

#include "calendar.h"
#include "model_time.h"

namespace tiegcm {
namespace {

std::expected<void, std::string> CheckInterval(ModelTime interval,
                                               int step_seconds,
                                               const char* name) {
  const std::int64_t seconds = interval.Seconds();
  if (seconds == 0) {
    return {};
  }
  if (seconds < 0 || seconds % step_seconds != 0) {
    return std::unexpected(std::string(name) +
                           " 的间隔必须是 step_seconds 的正整数倍");
  }
  return {};
}

// Multi-window: check each group's interval using the single-window rule (0 disables that window).
std::expected<void, std::string> CheckWindowsInterval(
    const std::vector<HistoryWindow>& series, int step_seconds,
    const char* name) {
  for (std::size_t i = 0; i < series.size(); ++i) {
    if (auto interval =
            CheckInterval(series[i].interval, step_seconds, name);
        !interval) {
      return std::unexpected(interval.error() + "（第 " +
                             std::to_string(i + 1) + " 组)");
    }
  }
  return {};
}

template <typename F, typename... Args>
std::expected<void, std::string> Invoke(const F& fn, Args&&... args) {
  if (!fn) {
    return {};
  }
  return fn(std::forward<Args>(args)...);
}

}  // namespace

std::expected<std::vector<StepRecord>, std::string> RunTimeLoop(
    const TimeLoop& loop, State* state, const LoopHooks& hooks) {
  if (state == nullptr) {
    return std::unexpected("RunTimeLoop: state 为空");
  }
  if (loop.step_seconds <= 0) {
    return std::unexpected("RunTimeLoop: step_seconds 必须为正");
  }
  if (loop.nstep < 0) {
    return std::unexpected("RunTimeLoop: nstep 不能为负");
  }
  if (auto interval = CheckWindowsInterval(loop.primary.series,
                                            loop.step_seconds, "主历史");
      !interval) {
    return std::unexpected(interval.error());
  }
  if (auto interval = CheckWindowsInterval(loop.secondary.series,
                                           loop.step_seconds, "次历史");
      !interval) {
    return std::unexpected(interval.error());
  }

  std::vector<StepRecord> written;
  ModelTime time = loop.start;
  // Carry year across steps (§7-13): day stays unwrapped, year is folded via CalendarOf.
  // When advance==0 CalendarOf returns unchanged, preserving single-day behavior.
  const auto fold_year = [&](ModelTime* t) {
    if (loop.start_year != 0) {
      t->year = CalendarOf(CalendarState{loop.start_year, loop.start_day},
                           t->day, loop.calendar_advance > 0)
                    .year;
    }
  };
  fold_year(&time);
  const WriteDecision echo =
      HistoryDue(0, time, loop.step_seconds, loop.primary, loop.secondary,
                 loop.echo_source);
  if (echo.Any()) {
    if (auto wrote = Invoke(hooks.write, 0, time, state->itp, echo, *state);
        !wrote) {
      return std::unexpected(wrote.error());
    }
    written.push_back(StepRecord{0, time, echo.primary, echo.secondary});
  }
  if (loop.nstep == 0) {
    return written;
  }

  for (std::int64_t istep = 1; istep <= loop.nstep; ++istep) {
    time = AddSeconds(time, loop.step_seconds);
    fold_year(&time);
    const int step_index = static_cast<int>(istep);
    if (auto prepared = Invoke(hooks.prepare, step_index, time); !prepared) {
      return std::unexpected(prepared.error());
    }
    if (auto pot = Invoke(hooks.potential, step_index, time, state); !pot) {
      return std::unexpected(pot.error());
    }
    if (auto advanced = Invoke(hooks.step, step_index, time, state);
        !advanced) {
      return std::unexpected(advanced.error());
    }
    if (auto dyn = Invoke(hooks.dynamo, step_index, time, state); !dyn) {
      return std::unexpected(dyn.error());
    }
    const WriteDecision due =
        HistoryDue(step_index, time, loop.step_seconds, loop.primary,
                   loop.secondary, loop.echo_source);
    if (due.Any()) {
      if (auto wrote =
              Invoke(hooks.write, step_index, time, state->itc, due, *state);
          !wrote) {
        return std::unexpected(wrote.error());
      }
      written.push_back(
          StepRecord{step_index, time, due.primary, due.secondary});
    }
    state->SwapTime();
    if (auto halo = Invoke(hooks.halo, state); !halo) {
      state->SwapTime();
      return std::unexpected(halo.error());
    }
  }
  return written;
}

}  // namespace tiegcm
