#ifndef TIEGCM_DYNAMICS_FILTER_H_
#define TIEGCM_DYNAMICS_FILTER_H_

#include <functional>

#include "constants.h"
#include "field.h"
#include "grid.h"
#include "ringfilter.h"

namespace tiegcm {

// filter_w（swdot.F:109-133）与 filter_uv（duv.F:908）中间那段
// 「收集整圈经度 → 只由 rank_lon==0 滤波 → 散回」的通信。dynamics 层不碰 MPI，
// 所以由编排层注入。传进来的场按 (lev0:lev1, 1:nlon+4, lat0:lat1) 分配，纬度
// 不含晕区；进来时本任务的 [lon0,lon1] 已就位，返回时同样只有这一段有保证。
// 单进程时整圈本来就在手上，回调直接是 RingFilterAllLatitudes。
using GlobalRingFilter =
    std::function<void(Field<3>*, int order, RingFilterKind kind)>;

// swdot.F:112-127 里 mytidi==0 的那一段：对每条纬圈依次调 RingFilter。
void RingFilterAllLatitudes(const DerivedConstants& constants, const Grid& grid,
                            Field<3>* f, int lev0, int lev1, int lat0, int lat1,
                            int order, RingFilterKind kind);

// filter_w（swdot.F:68）。w 至少要覆盖 (lev0:lev1, lon0:lon1, lat0:lat1)，
// 也只有这一段被读写，带晕区时晕区原样不动。lon_max 就是 nlonp4。结束时按
// swdot.F:147-156 把 |w| 钳到 wlimit = 0.007，防超级风暴把积分冲垮。
void FilterW(int lon_max, Field<3>* w, int lev0, int lev1, int lon0, int lon1,
             int lat0, int lat1, const GlobalRingFilter& filter);

// Fortran 里 filter_tn（dt.F:389 调）与 filter_uv（duv.F:488-490 调）是同一段
// 代码，都等于 FilterW 去掉末尾的 wlimit 钳制，所以合成一个函数：对「刚解出的
// 更新场」做极区环滤波。minor.F:546 的 filter_minor、comp.F:931 的 filter_o2o、
// oplus.F:117 的 filter_op 也是同一形状，因此 order 与 kind 是参数：现有的
// filter_tn/filter_uv 传 (3, kLinear)，WP3-4 的 filter_op 传 (3, kOplus)，
// minor 的 filter_minor（minor.F:621-702，环滤波在 676）是 order **3**、name 是
// 物种名（'N2D' 等，因此走 kLinear）；只有 comp 的 filter_o2o（comp.F:1132）是
// order 1。
void FilterUpdated(int lon_max, Field<3>* f, int lev0, int lev1, int lon0,
                   int lon1, int lat0, int lat1, const GlobalRingFilter& filter,
                   int order, RingFilterKind kind);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_FILTER_H_
