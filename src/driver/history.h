#ifndef TIEGCM_DRIVER_HISTORY_H_
#define TIEGCM_DRIVER_HISTORY_H_

#include <filesystem>

#include "input.h"
#include "model_time.h"

namespace tiegcm {

// Primary and secondary history write decision for wrhist. A config may have multiple
// time windows (Fortran mxseries=10, secondary 50); HistoryDue searches which window
// contains the current time and skips gaps between windows. new_series is true only at
// a window start, with two back-to-back corner cases (wrfhist.F:112-130/157-169):
//   (1) current start == previous window end -> not a new series (append to same file);
//   (2) start == previous window end and current time == start + interval -> new series
//       (last frame of previous file was already written at previous end; start new volume here).
// Windows with interval == 0 are disabled (legacy single-window semantics) and skipped.
struct WriteDecision {
  bool primary = false;
  bool secondary = false;
  bool new_primary_series = false;
  bool new_secondary_series = false;
  // Matched window index (0-based; -1 if none). Writer uses it to fetch delhist_secs for this volume.
  int primary_series = -1;
  int secondary_series = -1;

  [[nodiscard]] bool Any() const { return primary || secondary; }
};

// At istep==0, writes primary history if echo_source is true (source field echo).
// Secondary history writes only if time equals the first secstart and interval != 0.
// At istep>0, searches which window contains the time (skipping gaps); once matched,
// aligns to that window's interval and sets new_series per wrfhist's start/back-to-back rules.
// Windows with 0-second interval are disabled (legacy single-window semantics).
[[nodiscard]] WriteDecision HistoryDue(int istep, ModelTime time,
                                       int step_seconds,
                                       const HistorySpec& primary,
                                       const HistorySpec& secondary,
                                       bool echo_source);

// Frames already written in the current volume. Volume starts at 0 (the caller-provided path).
struct HistoryCursor {
  int volume = 0;
  int frames = 0;
};

struct HistoryPlacement {
  int volume = 0;
  bool new_file = false;
};

// Corresponds to fullfile checked before writing in output.F. Advances to the next volume
// once frames in the current volume reaches max_histories; also advances on new_series,
// except the very first frame of the run stays in volume 0. Primary uses >= and secondary
// uses ==, which is identical for a counter starting at 0 and incrementing by 1 per frame.
// Call only when a frame is actually being written on this step. max_histories must be positive.
[[nodiscard]] HistoryPlacement PlaceHistoryFrame(HistoryCursor* cursor,
                                                 bool new_series,
                                                 int max_histories);

// Volume 0 uses the original path. Volume k (k>=1) is the (k+1)-th file, named
// stem_(k+1) plus the original extension in the same directory. Fortran requires listing
// enough OUTPUT entries in the namelist upfront; JSON has one path, so subsequent files
// are derived by this rule while the first keeps its original name.
[[nodiscard]] std::filesystem::path HistoryVolumePath(
    const std::filesystem::path& first, int volume);

}  // namespace tiegcm

#endif  // TIEGCM_DRIVER_HISTORY_H_
