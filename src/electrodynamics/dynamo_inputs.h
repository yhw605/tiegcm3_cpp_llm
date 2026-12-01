#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_INPUTS_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_INPUTS_H_

#include <expected>
#include <span>
#include <string>
#include <vector>

#include "dynamo_coupling.h"
#include "dynamo_integrals.h"

namespace tiegcm {

// 把地理网格上的中性风、电导率和高度收成 RunPdynamo 要的磁网格输入。
// 对应 dynamo_inputs（pdynamo.F:310-756）加 calc_adotv（758-859）。
// 重网格走 DynamoRegrid 里的 ESMF 路由。串行整域：磁赤道就是
// j=(nmlat+1)/2 那一行，不再做 mp_mageq。
//
// 地理场是内点 i=1..nlon、j=1..nlat、k=1..nlevp1，k 最快。高度和风是
// cm、cm/s。磁网格上的 zpot 改成 km，低于 90 km 的钳到 90；zpot_raw_km
// 留着未钳的那一份，给 pthreed。

struct DynamoGeoColumns {
  int nlon = 0;
  int nlat = 0;
  int nlevp1 = 0;
  int nmlev_diff = 0;
  std::span<const double> un, vn, wn, z, ped, hall, je1, je2;
  // 地理内点上的 apex 基。dvec 的分量序与 MagneticGeometry::DvecIdx 相同，
  // 但经度只到 nlon（不含周期列）。be3arr 单位 nT。
  std::span<const double> dvec, dddarr, be3arr, alatm, zb, bmod;
  std::span<const double> ylatm, rcos0s, dt1dts;
  bool current_pg = false;
};

// 七个动态 3D 场按 rank 分工做 geo→mag 重网格（f = 0 ped、1 hall、2 adotv1、
// 3 adotv2、4 je1、5 je2、6 z，owner = f % size，np=1 时全是 0）。但这些场的**输入**
// 依赖不止自己：adotv1/adotv2 要 un/vn/wn 与 z，ped/hall 也要 z。所以「谁需要哪个
// 地理场」是一张固定的表，驱动的收集（决定每个场交给谁）与 PrepareDynamoInputs
// （决定建哪几份源数组）必须用同一份规则，否则会出现「需要却没收到」。
struct DynamoGeoNeeds {
  std::vector<int> z_roots;     // 需要标高 z 的 rank
  std::vector<int> vel_roots;   // 需要 un/vn/wn 的 rank
  std::vector<int> ped_roots;   // 需要 ped 的 rank
  std::vector<int> hall_roots;  // 需要 hall 的 rank
  // 压强梯度电流是驱动里算的（不在那七场里），但它的消费者同样只有它的 owner：
  // 收口成这张表，`PressureCurrent` 与 `PrepareDynamoInputs` 才不会错位。
  std::vector<int> je1_roots;
  std::vector<int> je2_roots;
  [[nodiscard]] static bool Contains(const std::vector<int>& v, int rank) {
    for (const int r : v) {
      if (r == rank) {
        return true;
      }
    }
    return false;
  }
};

[[nodiscard]] DynamoGeoNeeds DynamoGeoNeedsSchedule(int size);

struct DynamoPrepared {
  DynamoIntegralInput integrals;
  std::vector<double> zpot_raw_km;
};

[[nodiscard]] std::expected<DynamoPrepared, std::string> PrepareDynamoInputs(
    const DynamoGeoColumns& geo, const DynamoRegrid& routes);

// 同一节点的共享窗口，十段连续：ped、hall、z、un、vn、wn、je1、je2、adotv1、
// adotv2，每段 `n_one = nlat*nlon*nmlev`。不在同一节点（或分配失败）时返回 false，
// 调用方改走原来的整场收集。窗口在进程里按尺寸复用。
[[nodiscard]] bool DynamoSharedBase(std::size_t n_one, double** ten);

// 调用前，每个 rank 已把本块的模式层写进前六段（层号 k 落在 extra 之上），电流
// 打开时两个 root 已把 je1/je2 的模式层写进第六、七段。函数里按纬圈外推和
// adotv，再只重网格本 rank 的磁纬带。
[[nodiscard]] std::expected<DynamoPrepared, std::string>
PrepareDynamoInputsShared(const DynamoGeoColumns& geo,
                          const DynamoRegrid& routes, double* const* fields);
[[nodiscard]] std::expected<void, std::string> PrepareDynamoInputsSharedInto(
    const DynamoGeoColumns& geo, const DynamoRegrid& routes,
    double* const* fields, DynamoPrepared* out);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_INPUTS_H_
