#ifndef TIEGCM_PARALLEL_GLOBAL_GATHER_H_
#define TIEGCM_PARALLEL_GLOBAL_GATHER_H_

#include <functional>
#include <vector>

#include "domain.h"
#include "grid.h"

namespace tiegcm {

// 把分布式场的「模型内点」收成全局紧凑数组，每个 rank 都拿到一份完整副本。
// 发电机（DYNAMO=1）的重网格与求解是整域的：每步先把 State 里参与求解的场收
// 到全局，再用同一套 ESMF 路由/线性系统在各 rank 上算出逐位相同的结果。
//
// 内点：经度 i=max(3, Lon0)..min(nlon+2, Lon1)，纬度 j=Lat0..Lat1。
// 输出：nlev × nlat × nlon，行主序 [((j-1)*nlon + (i-3))*nlev + (k-1)]，
// 与 dynamo_driver 的 PackGeographic 同布局（compact i=1 ↔ 模型 i+2）。
[[nodiscard]] std::vector<double> GatherGlobal3d(
    const Grid& grid, const Domain& domain, int nlev,
    const std::function<double(int k, int i, int j)>& at);

// 4D 场按指定时间层的取法，调用方把它包成上面那个 at。
[[nodiscard]] std::vector<double> GatherGlobal4d(
    const Grid& grid, const Domain& domain, int nlev, int time_level,
    const std::function<double(int k, int i, int j, int level)>& at);

// 带晕区的整网格：经度 i=1..nlon+4（含两端周期列）、纬度 j=0..nlat+1（含极点
// 行），输出 [((j)*nlonp4 + (i-1))*nlev + (k-1)]。magpres_grav 的水平差分要读
// i±1、j±1，用的就是这一圈（见 electrodynamics/magpres.h 的下标说明）。
//
// 归属：经度任务按 Domain 的 [Lon0,Lon1] 分割 1..nlon+4；第 0 行归最南的纬度
// 任务、第 nlat+1 行归最北的。这些格子都在 owner 自己的存储里（晕区由
// FillHalos 填，未被填的 3D 量是构造时的 0），所以 np=1 与 np>1 取到同一份值。
[[nodiscard]] std::vector<double> GatherGlobalHalo3d(
    const Grid& grid, const Domain& domain, int nlev,
    const std::function<double(int k, int i, int j)>& at);

[[nodiscard]] std::vector<double> GatherGlobalHalo4d(
    const Grid& grid, const Domain& domain, int nlev, int time_level,
    const std::function<double(int k, int i, int j, int level)>& at);

// 只把整份数组交给 root：所有 rank 都参加，但只有 root 分配整球数组并做逐格散写。
// 发电机收集里「六个场发给所有人」是这一格的主要成本，而 np16 下大多数 rank 一个场
// 都用不到（重网格按 rank 分工，见 electrodynamics/dynamo_inputs 的 owns 规则）。
void GatherGlobal3dToRoot(const Grid& grid, const Domain& domain, int nlev,
                          const std::function<double(int k, int i, int j)>& at,
                          int root, std::vector<double>* out);

void GatherGlobal4dToRoot(
    const Grid& grid, const Domain& domain, int nlev, int time_level,
    const std::function<double(int k, int i, int j, int level)>& at, int root,
    std::vector<double>* out);

// 一次 Alltoallv 完成「按 root 分工的若干地理场整域收集」。上面那两个 ToRoot 版本
// 每个场要一次 collective，np16 下六场要 13–16 次：每次都是全员参加、只有 root 收，
// 于是既串行又互相等（实测 gather 那一格 0.047–0.075 秒/步）。这里把字节数保持不变
// （还是每份场只发给需要它的 root），只把 collective 合成一次、散写也摊到各收件人身上。
struct GlobalFieldWants {
  // 读模型口径的一格；三维场忽略 level。
  std::function<double(int k, int i, int j, int level)> at;
  int level = 0;
  std::vector<int> roots;  // 需要这份场整域副本的 rank
};
// out[f] 只在 wants[f].roots 含本 rank 时有内容（整域紧凑布局，与 GatherGlobal3dToRoot
// 交给 root 的那份逐位相同），否则留空。
//
// 中转缓冲按步复用：整域六场的目的地 + 收发两侧 staging 每步现分配约 36 MB，而缺页与
// TLB shootdown 比写入本身贵（与 DynamoSession 里 basis_* 同一条理由，20 号 §6.102）。
// 目的数组不再预置零——各 sender 的盒子正好拼成 i=1..nlon × j=1..nlat，每一格都会被
// 覆盖；只有拼不满（分解改变、或有重叠）时才补那一次零。
struct GlobalGatherScratch {
  std::vector<double> pack, stage, local;
  std::vector<int> scount, sdisp, rcount, rdisp, boxes, blk, nneed;
  // 描述符缓存：分解/场数/层数不变就一直有效，`MPI_Allgather(corners)` 因此一个 run
  // 只走一次。`tiles` 决定目的地要不要补那一次零。
  int ready = 0;
  int ready_nf = 0;
  int ready_nlev = 0;
  int ts = 0;
  int tr = 0;
  bool tiles = false;
};

void GatherGlobalFieldsToRoots(const Grid& grid, const Domain& domain, int nlev,
                               const std::vector<GlobalFieldWants>& wants,
                               GlobalGatherScratch* sc,
                               std::vector<std::vector<double>>* out);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_GLOBAL_GATHER_H_