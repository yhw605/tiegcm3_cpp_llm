#ifndef TIEGCM_DRIVER_HISTORY_H_
#define TIEGCM_DRIVER_HISTORY_H_

#include <filesystem>

#include "input.h"
#include "model_time.h"

namespace tiegcm {

// wrhist 对单条主历史、单条次历史的判定。一条配置可以有多段时间窗
// （Fortran mxseries=10、次历史 50 组）；HistoryDue 逐窗找时刻落在哪一组里，
// 落在空隙里就不写。new_series 只有落在某组起点才是真，另有两个首尾相接的
// 边角（wrfhist.F:112-130/157-169）：
//   (1) 起点恰好是上一组终点 → 不是新序列（同一文件续写）；
//   (2) 起点 == 上一组终点、且当前时刻是起点 + 一个 interval → 是新序列
//       （上一文件的最后一帧已在上一组终点写过，新卷从这里另起）。
// interval 为 0 的窗是关闭的（单窗旧语义），直接跳过。
struct WriteDecision {
  bool primary = false;
  bool secondary = false;
  bool new_primary_series = false;
  bool new_secondary_series = false;
  // 命中的窗号（0-based；没命中为 -1）。写出方用它取本卷的 delhist_secs。
  int primary_series = -1;
  int secondary_series = -1;

  [[nodiscard]] bool Any() const { return primary || secondary; }
};

// istep==0 时，echo_source 为真则写出主历史（源场回显）。
// 次历史只在时刻等于第一组 secstart 且 interval 非 0 时写出。
// istep>0 时，逐窗找时刻落在哪一组里（落在空隙里就不写）；命中后按该组的
// interval 落格，new_series 按 wrfhist 的起点/首尾相接规则定。
// interval 的秒数为 0 的窗是关闭的（单窗旧语义）。
[[nodiscard]] WriteDecision HistoryDue(int istep, ModelTime time,
                                       int step_seconds,
                                       const HistorySpec& primary,
                                       const HistorySpec& secondary,
                                       bool echo_source);

// 当前卷上已经写出的帧。volume 从 0 起，0 就是调用方给的那条路径。
struct HistoryCursor {
  int volume = 0;
  int frames = 0;
};

struct HistoryPlacement {
  int volume = 0;
  bool new_file = false;
};

// 对应 output.F 里写之前看的 fullfile。本卷帧数已经达到 max_histories，下一帧
// 就换卷；new_series 为真也换卷，但整次运行的第一帧留在卷 0。主历史用 >=、
// 次历史用 ==，对从 0 开始、每次只加一帧的计数是同一条线。只在这一步真要写时
// 调用。max_histories 必须为正。
[[nodiscard]] HistoryPlacement PlaceHistoryFrame(HistoryCursor* cursor,
                                                 bool new_series,
                                                 int max_histories);

// 卷 0 用原来的路径。卷 k（k>=1）是第 k+1 个文件，名字是 stem_(k+1) 加原扩展名，
// 目录不变。Fortran 要 namelist 预先列够 OUTPUT；JSON 只有一条路径，所以从
// 第二个文件起按这个规则派生，第一条保持原名。
[[nodiscard]] std::filesystem::path HistoryVolumePath(
    const std::filesystem::path& first, int volume);

}  // namespace tiegcm

#endif  // TIEGCM_DRIVER_HISTORY_H_
