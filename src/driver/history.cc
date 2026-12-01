#include "history.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tiegcm {
namespace {

bool OnGrid(ModelTime time, ModelTime start, ModelTime stop, int step_seconds,
            ModelTime interval) {
  const std::int64_t nsecs = time.Seconds();
  const std::int64_t n0 = start.Seconds();
  const std::int64_t n1 = stop.Seconds();
  const std::int64_t every = interval.Seconds();
  if (every <= 0 || nsecs < n0 || nsecs > n1) {
    return false;
  }
  const std::int64_t nstep_hist = every / step_seconds;
  if (nstep_hist <= 0) {
    return false;
  }
  const std::int64_t istep_series = (nsecs - n0) / step_seconds;
  return istep_series % nstep_hist == 0;
}

}  // namespace

WriteDecision HistoryDue(const int istep, const ModelTime time,
                         const int step_seconds, const HistorySpec& primary,
                         const HistorySpec& secondary, const bool echo_source) {
  WriteDecision out;
  if (step_seconds <= 0) {
    return out;
  }
  if (istep == 0) {
    if (echo_source) {
      out.primary = true;
      out.new_primary_series = true;
      if (!primary.series.empty()) {
        out.primary_series = 0;
      }
    }
    if (!secondary.series.empty() &&
        secondary.series.front().interval.Seconds() > 0 &&
        time.Seconds() == secondary.series.front().start.Seconds()) {
      out.secondary = true;
      out.new_secondary_series = true;
      out.secondary_series = 0;
    }
    return out;
  }
  // Per-window lookup from wrfhist: the first matching window is the active series (none if in a gap).
  const auto find_series = [&](const std::vector<HistoryWindow>& series) {
    for (std::size_t i = 0; i < series.size(); ++i) {
      if (series[i].interval.Seconds() <= 0) {
        continue;  // A window with interval == 0 is disabled.
      }
      const std::int64_t nsecs = time.Seconds();
      if (nsecs >= series[i].start.Seconds() &&
          nsecs <= series[i].stop.Seconds()) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };
  // newseries corner cases from wrfhist.F:112-130/157-169 (including abutting windows).
  const auto is_new_series = [&](const std::vector<HistoryWindow>& series,
                                 int hit) {
    const std::int64_t nsecs = time.Seconds();
    const std::int64_t n0 = series[static_cast<std::size_t>(hit)].start.Seconds();
    bool beginning = (nsecs == n0);
    if (beginning && hit > 0 &&
        nsecs ==
            series[static_cast<std::size_t>(hit) - 1].stop.Seconds()) {
      beginning = false;
    } else if (!beginning && hit > 0) {
      const std::int64_t hist =
          series[static_cast<std::size_t>(hit)].interval.Seconds() /
          step_seconds * step_seconds;
      if (nsecs - hist == n0 &&
          n0 == series[static_cast<std::size_t>(hit) - 1].stop.Seconds()) {
        beginning = true;
      }
    }
    return beginning;
  };
  const int prim = find_series(primary.series);
  if (prim >= 0) {
    const HistoryWindow& window = primary.series[static_cast<std::size_t>(prim)];
    if (OnGrid(time, window.start, window.stop, step_seconds,
               window.interval)) {
      out.primary = true;
      out.primary_series = prim;
      out.new_primary_series = is_new_series(primary.series, prim);
    }
  }
  const int sech = find_series(secondary.series);
  if (sech >= 0) {
    const HistoryWindow& window =
        secondary.series[static_cast<std::size_t>(sech)];
    if (OnGrid(time, window.start, window.stop, step_seconds,
               window.interval)) {
      out.secondary = true;
      out.secondary_series = sech;
      out.new_secondary_series = is_new_series(secondary.series, sech);
    }
  }
  return out;
}

HistoryPlacement PlaceHistoryFrame(HistoryCursor* cursor, const bool new_series,
                                   const int max_histories) {
  const bool full = cursor->frames >= max_histories;
  const bool first_of_run =
      cursor->frames == 0 && cursor->volume == 0 && new_series;
  if (new_series || full) {
    if (!first_of_run) {
      ++cursor->volume;
    }
    cursor->frames = 0;
  }
  HistoryPlacement out;
  out.volume = cursor->volume;
  out.new_file = new_series || full;
  ++cursor->frames;
  return out;
}

std::filesystem::path HistoryVolumePath(const std::filesystem::path& first,
                                        const int volume) {
  if (volume <= 0) {
    return first;
  }
  const std::string stem = first.stem().string();
  const std::string extension = first.extension().string();
  std::filesystem::path path = first;
  path.replace_filename(stem + "_" + std::to_string(volume + 1) + extension);
  return path;
}

}  // namespace tiegcm
