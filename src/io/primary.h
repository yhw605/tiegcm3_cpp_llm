#ifndef TIEGCM_IO_PRIMARY_H_
#define TIEGCM_IO_PRIMARY_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

#include "domain.h"
#include "history_meta.h"
#include "model_time.h"
#include "state.h"

namespace tiegcm {

// 把各秩的时间层 `time_level` 上的内部格点写成主历史的一帧：0 号秩建/开文件并
// 收齐整圈，其余秩把各自的条带发过去。**帧号不保存在这里**——它取自文件自己的
// `time` 维长度，所以同一个文件按次序调用两次就得到两帧。
//
// `time_level` 必须由调用方给，不能在这里替它决定。口径来自 Fortran 的原文注释
//（[`advance.F:143-144`](../../../tiegcm/src/advance.F)）：「Source was read into
// data(:,:,:,itp), and output always writes from data(:,:,:,itc)」——写出永远读
// `itc`，而源场那一帧是靠回显前后的两次交换（145-147 与 178-181）凑出来的。C++ 侧
// 不做那个交换戏法：`ReadSource` 填 `itp`，于是第 0 帧读 `itp`、步帧读 `itc`，两个
// 时刻各读自己那一层。写死成任何一个都会在多步时出错：读 `itp` 会让整份历史系统性
// 晚一步，而单步测试结构上看不见这件事（唯一被写过的一帧就是回显帧）。
//
// `new_series` 对应 Fortran 的 `newseries_prim`：真则重建文件并写坐标/定义变量，
// 假则以写模式打开既有文件追加一帧（变量名不在文件里就算错）。名字表的顺序在所有
// 秩上必须相同。
std::expected<void, std::string> WritePrimaryFrame(
    const std::filesystem::path& path, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, ModelTime when,
    const std::vector<std::string>& names, const State& state, int time_level,
    bool new_series, const HistoryNotes& notes = {},
    const LowerBoundaries* lower = nullptr);

}  // namespace tiegcm

#endif  // TIEGCM_IO_PRIMARY_H_
