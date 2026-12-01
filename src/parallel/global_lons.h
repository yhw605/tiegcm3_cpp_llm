#ifndef TIEGCM_PARALLEL_GLOBAL_LONS_H_
#define TIEGCM_PARALLEL_GLOBAL_LONS_H_

#include <functional>
#include <span>
#include <utility>

#include "domain.h"
#include "field.h"
#include "grid.h"

namespace tiegcm {

// mp_gatherlons_f3d（mpi.F:2554）：把同一纬度行里各任务的经度段收集到该行最左
// 的任务（rank_lon == 0）上。场须按 (lev0:lev1, 1:nlon+4, lat0:lat1) 分配，即
// 经度是整圈、纬度**不含**晕区。进来时本任务的 [lon0,lon1] 已就位，其余位置
// 内容无意义；返回后只有 rank_lon == 0 的任务持有完整的 1:nlon+4，其余任务的
// 场不变。
//
// 因为分解覆盖 1..nlon+4 且各任务的段互不相交，收集完之后 rank_lon == 0 手上
// 就是整圈，四个周期点也在里面（它们属于最左与最右两个任务）。这正是
// filter_w/filter_uv 能在收集之后直接调 ringfilter 的前提。
//
// ntask_lon == 1 时整圈本来就在本任务里，两个函数都是空操作。
void GatherLons3d(const Grid& grid, const Domain& domain, int ntask_lon,
                  int lev0, int lev1, Field<3>* field);

// mp_scatterlons_f3d（mpi.F:2666）：上一步的逆。进来时 rank_lon == 0 的任务
// 持有完整的 1:nlon+4；返回后每个任务的 [lon0,lon1] 都是滤波后的值，其余位置
// 内容无意义。
void ScatterLons3d(const Grid& grid, const Domain& domain, int ntask_lon,
                   int lev0, int lev1, Field<3>* field);

// 与上面那一对同一份数据，但把「谁算哪几纬」分给同一纬度行的 ntask_lon 位，而不
// 是让最左那一位独算（20 号 §6.89：整圈滤波在 np16 每步被调十次，而四个经度任务
// 里只有一个在算，它每次还要收 1.47 MB、发 1.47 MB）。两个函数合起来是一次
// Alltoallv 进、一次 Alltoallv 出：
//   1) `GatherLonsToLatChunks`：每位把自己这些列 × 整段内部纬度按接收者的纬度块交出去，
//      收回「整圈列 × 自己的块」，返回自己的纬度块 [sub0, sub1]（块划分由
//      `Distribute1d(1, lat1-lat0+1, ntask_lon, rank_lon)` 唯一决定，空块时
//      sub1 < sub0）。
//   2) 调用者在**自己的块**上做那段与纬度无关的计算（环滤波逐纬独立，分纬不改一位）。
//   3) `ScatterLonsFromLatChunks`：把每位算好的「整圈列 × 自己的块」按列发回各列的
//      owner，于是每位的 [lon0,lon1] × [lat0,lat1] 都是算好的值。
// 每 rank 每次搬的量与 `GatherLons3d + ScatterLons3d` 相当（0.37 MB 发 + 0.30 MB 收），
// 但不再由 `rank_lon == 0` 独担 1.47 + 1.47。ntask_lon == 1 时两次都是空操作。
void EnsureGlobalLonsRowComm(const Domain& domain, int ntask_lon);

std::pair<int, int> GatherLonsToLatChunks(const Grid& grid,
                                          const Domain& domain, int ntask_lon,
                                          int lev0, int lev1, Field<3>* field);
void ScatterLonsFromLatChunks(const Grid& grid, const Domain& domain,
                              int ntask_lon, int lev0, int lev1,
                              Field<3>* field);

// 若同纬行支持共享内存且 ntask_lon > 1，仅搬运 active_lats 到共享窗口并由行内
// 各 rank 均分就地调 fn(lat, slice)，再搬回各自经度段。成功返回 true。
bool FilterActiveLonsShared(
    const Grid& grid, const Domain& domain, int ntask_lon, int lev0, int lev1,
    std::span<const int> active_lats, Field<3>* field,
    const std::function<void(int lat, double* slice)>& fn);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_GLOBAL_LONS_H_
