#ifndef TIEGCM_DRIVER_DYNAMO_DRIVER_H_
#define TIEGCM_DRIVER_DYNAMO_DRIVER_H_

#include <array>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "dynamo.h"
#include "dynamo_coupling.h"
#include "dynamo_inputs.h"
#include "global_gather.h"
#include "high_lat_potential.h"
#include "state.h"

namespace tiegcm {

class Domain;
class Grid;
class Surface;
struct MagneticGeometry;
struct MagneticGrid;
struct SunLocation;

// PressureCurrent 的收件侧中转：je1/je2 各一份整域数组（nlon*nlat*nlev double），
// 原来每步现分配再清零一次，np16 下就是 18.8 MB 的无用写入（`periodic` 那一格）。
// `boxes/counts/displs` 是各任务矩形块的描述符：一个 run 里分解不变，所以盒子表
// 只在第一次要一次 Allgather，之后连 sendcounts 一起查表（§6.104）。
struct PressureCurrentScratch {
  std::vector<double> local, all;
  std::vector<int> boxes, counts, displs;
  std::vector<int> sendcounts, senddispls, recvcounts, recvdispls;
  int boxes_ready = 0;  // 缓存描述符时记下的秩数；换了分解就重取
  int total = 0;        // Σ counts[p]，即收件侧那一份整域中转的长度
  // 非空时每个 rank 把本块 je 直接写进共享窗口（nmlev，模式层在 extra 之上），
  // 不再做那次 Alltoallv。两个指针要一起给，np=1 或没接共享窗口时留空。
  double* je1_nm = nullptr;
  double* je2_nm = nullptr;
  int je_nmlev = 0;
  int je_extra = 0;
};

// 一步 DYNAMO=1 要跨过主循环活着的重网格与 phim3d。
// 求解是整域的、每个 rank 各算一份：每步先把 State 的内点收成全局场
// （parallel/global_gather.h），各 rank 用同一套 ESMF 路由与线性系统得到逐位
// 相同的 phim3d，写回电位/电场时各写自己的模型列（np=1 时即整域）。
struct DynamoSession {
  DynamoRegrid maps;
  std::vector<double> phim3d;
  std::span<const double> phim3d_view;
  // 高纬混合后的二维磁电位，以及（仅当次历史要 ED1/ED2 时）pthreed 的三维电场。
  // 下标同 PthreedOutput：phim2d 为 (j-1)*nmlonp1+(i-1)，ed 为 k 最快。
  std::vector<double> phim2d;
  std::vector<double> ed1;
  std::vector<double> ed2;
  // current_kq 时的磁网格电流。空表示这一步没算。
  std::vector<double> jqr, je13d, je23d, kqphi, kqlam, zmag;
  // 基函数的紧凑重排：dvec/dddarr/be3arr/alatm/zb/bmod 在一个 run 里不变，
  // 原来每步重排一遍并现分配 ~1 MB。电流的两份紧凑数组同理是每步现分配 9.4 MB，
  // 在 np16 上缺页与 TLB shootdown 比写入本身贵一个量级（2026-10-21 量到 0.045
  // 秒/步只为了那两次 assign）。都挪到这里，按步复用容量。
  std::vector<double> basis_dvec, basis_dddarr, basis_be3, basis_alatm,
      basis_zb, basis_bmod;
  std::vector<double> je1, je2;
  // 磁→模式层的三条整域中间量，同样按步复用容量（见 dynamo_coupling.h）。
  MagneticToModelScratch mag_to_model;
  // 收集段与电流段的整域中转，同样按步复用容量（20 号 §6.102）：`geo_global` 是
  // 收成整域的六场，PrepareDynamoInputs 里的 span 直接指它，所以它必须活过那一次调用。
  std::vector<std::vector<double>> geo_global;
  GlobalGatherScratch gather_scratch;
  PressureCurrentScratch pg_scratch;
  DynamoPrepared prepared_scratch;
  PdynamoOutput pdynamo_scratch;
  PdynamoInput pdynamo_input_scratch;
  // np=1 时用本进程持久连续缓冲（10 段），复用 PrepareDynamoInputsSharedInto
  // 高速路径（批量重网格 + 2D 缓存 + 零每步大数组分配）。
  std::vector<double> local_ten_buf;
  const Grid* grid = nullptr;
  const Domain* domain = nullptr;
  const MagneticGeometry* geometry = nullptr;
  const MagneticGrid* magnetic_grid = nullptr;
};

struct DynamoForcing {
  double ctpoten = 0;
  double by_imf = 0;
  bool heelis = true;
  // weimer 为真时 prescribed 是本步已经算好的 phihm 与 wei05loc 椭圆。
  // none 为真时高纬电位为 0，椭圆仍走 aurora_cons（heelis 限幅关掉）。
  bool weimer = false;
  bool none = false;
  // getamie 已经把 tiepot 放进 amie_phihm。椭圆的 offc 仍走 aurora_cons，
  // theta0 换成 crad，crit 固定 35°/40°。
  bool amie = false;
  const std::vector<double>* amie_phihm = nullptr;
  std::array<double, 2> amie_crad{};
  const HighLatOutput* prescribed = nullptr;
  bool current_pg = false;
  bool current_kq = false;
  const SunLocation* sun = nullptr;
  // 折叠前 zigm1/zigm2 与 mage_ucurrent 的 nsrhs，经 mag2geo_2d 写到地理子域。
  // 三个一起给。空着就不写。
  Surface* gzigm1 = nullptr;
  Surface* gzigm2 = nullptr;
  Surface* gnsrhs = nullptr;
  // mage_mag2mag：phihm 整场换成 apotm。空着就仍走经验电位。
  const std::vector<double>* gamera_apotm = nullptr;
  double gamera_aurllb_n = 0;
  double gamera_aurllb_s = 0;
  // 求解之后把折叠前的 zigm1/zigm2 抄出来，下一步 export_remix 用。
  // 空着就不抄。两块都要是全磁网格那么大。
  std::vector<double>* export_zigm1 = nullptr;
  std::vector<double>* export_zigm2 = nullptr;
};

// define_phim3d：把源场 poten 的 itp 层重网格成 phim3d。电位全 0 时结果全 0。
[[nodiscard]] std::expected<DynamoSession, std::string> OpenDynamo(
    const Grid& grid, const Domain& domain, const MagneticGeometry& geometry,
    const MagneticGrid& magnetic_grid, const State& state);

// pefield：由当前 phim3d 写 state 的 ex/ey/ez。在动力学步之前调用。
[[nodiscard]] std::expected<void, std::string> ApplyGeographicElectric(
    const DynamoSession& session, State* state);

// idynamo 块：calc_wn、可选的 magpres_grav、PrepareDynamoInputs、RunPdynamo、
// prepare_phig3d。phim3d 留给下一步的 pefield；poten 的 itc 层写成地理电位。
[[nodiscard]] std::expected<void, std::string> SolveDynamo(
    DynamoSession* session, const DynamoForcing& forcing, State* state,
    bool magnetic_electric = false);

}  // namespace tiegcm

#endif  // TIEGCM_DRIVER_DYNAMO_DRIVER_H_
