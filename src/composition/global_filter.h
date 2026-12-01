#ifndef TIEGCM_COMPOSITION_GLOBAL_FILTER_H_
#define TIEGCM_COMPOSITION_GLOBAL_FILTER_H_

#include "constants.h"
#include "domain.h"
#include "filter.h"
#include "grid.h"

namespace tiegcm {

// filter_w（swdot.F:109-133）与 filter_uv（duv.F:908）中间那段通信的实现：
// GatherLons3d 把整圈经度收到本纬度行最左的任务，只有 rank_lon == 0 调
// RingFilterAllLatitudes，再 ScatterLons3d 散回。
//
// 放在 composition 是因为它同时要 parallel 的通信原语和 dynamics 的环滤波，而
// dynamics 不许碰 MPI、parallel 又看不见 dynamics。回调从场自身的 Origin/Extent
// 取层与纬度范围，所以 filter_w（1..nlevp1）与 filter_uv（1..nlev）共用一个。
//
// 返回的 lambda 按引用捕获 constants/grid/domain，调用期间它们必须活着。
[[nodiscard]] GlobalRingFilter MakeGlobalRingFilter(
    const DerivedConstants& constants, const Grid& grid, const Domain& domain,
    int ntask_lon);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_GLOBAL_FILTER_H_
