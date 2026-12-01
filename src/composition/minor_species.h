#ifndef TIEGCM_COMPOSITION_MINOR_SPECIES_H_
#define TIEGCM_COMPOSITION_MINOR_SPECIES_H_

#include <array>
#include <vector>

#include "constants.h"
#include "domain.h"
#include "filter.h"
#include "grid.h"
#include "qinite.h"
#include "state.h"
#include "surface.h"

namespace tiegcm {

// minor.F 的推进核。微量物种在 Fortran 里是「一个核 + 四个物种各一份模块量」：
// comp_<sp> 写本物种的源汇与边界（<sp>_module），minor_<sp> 只是把那些模块量
// 连同物种常数一起交给 minor。这里保持同一形状：MinorSpeciesData 对应一个物种
// 的模块量，AdvanceMinor 对应 minor.F:2-619 加 filter_minor（621-702）。
//
// 时间层与 Fortran 逐条一致：输入的组分、涡流扩散用的 omega 与待推进的物种都取
// time_level（dynamics.F 传 itp），只有 omega 例外——minor 拿的是 swdot 本步写好
// 的 itc 那一份（dynamics.F:497），与 qjoule_tn 用的 itp 不是同一层。输出写
// output_level（itc）的晕区内列与周期列，纬度晕区不写（Fortran 也只写 lon0:lon1
// 与四个周期列）。

// 一个物种的静态参数（comp_<sp>.F 模块里那几个数）。
struct MinorSpecies {
  // 物种名只用于诊断与可读性；Fortran 把它传给 ringfilter 选重构分支，微量物种
  // 都不是 'OPLUS'，因此一律走 kLinear。
  const char* name;
  double rmx;  // 该物种的分子量 rmass_<sp>
  double
      alfax;  // 热扩散系数 alfa_<sp>（四个物种里只有 N2D 是 0.，见 comp_n2d.F:27）
  std::array<double, 4> phix;  // 互扩散系数向量 phi_<sp>(4)
};

// Fortran 的 <sp>_prod / <sp>_loss / <sp>_lbc / <sp>_ubc 四份模块数组
//（comp_n2d.F:19-23 的分配）。prod/loss 在 Fortran 里分配时**不带**晕区，
// 这里照做：下标 (k, i, lat)，k 从 1 到 nlevp1、i 从 lon0 到 lon1、lat 从 lat0
// 到 lat1。lbc 的第一个下标是边界条件的三个系数 A/B/C（Fortran 的 (i,1:3,lat)），
// 这里按 (分量, i, lat) 存放，分量 1..3。
struct MinorSpeciesData {
  MinorSpeciesData(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  Field<3> prod;
  Field<3> loss;
  Field<3> lbc;
  Surface ubc;
};

// minor 的一次推进所需的全部暂存。Fortran 里它们是 minor 的局部数组，形状照抄
//（ftm1_jdif 带 ±2 晕区是因为要做周期列与经度交换，其余不带）。
struct MinorScratch {
  MinorScratch(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  void BeginStepCache() {
    use_step_cache = true;
    step_cache_ready = false;
  }
  void EndStepCache() {
    use_step_cache = false;
    step_cache_ready = false;
  }

  Field<3> ftm1_jdif;    // minor.F:106-107，含经度与纬度晕区
  Field<3> ftm1_smooth;  // minor.F:103-104
  Field<3> f_out;        // 解出的 itc 层，含晕区形状，写回 State 时用内部列
  Field<3> f_tm1_out;    // 时间平滑后的 n-1 层

  // 同一步内四个微量物种（N2D/N4S/NO/AR）共用的中性场与求逆产物（按纬度片平坦存储）。
  bool use_step_cache = false;
  bool step_cache_ready = false;
  int cache_nlat = 0;
  int cache_count = 0;
  int cache_nlon = 0;
  std::vector<double> c_pso2, c_pso1, c_pshe, c_dmdz_raw, c_dmdz, c_xmbar_k;
  std::vector<double> c_w0, c_w1, c_w2, c_ax_base, c_tni, c_eddyp, c_eddyq,
      c_eddyr, c_dfactor;
};

// 推进一个物种所需的外部信息。环滤波与晕区交换都由编排层注入——minor 自己不许
// 碰 MPI（14 号文档 §1.1）。
struct MinorEnvironment {
  const DerivedConstants* constants;
  const Grid* grid;
  const Domain* domain;
  int ntask_lon = 1;
  int ntask_lat = 1;
  // filter_minor 要的整圈经度收集，与 dt/duv/oplus 用的是同一个回调机制，
  // 这里传 order 3、kLinear。
  GlobalRingFilter filter;
  // lbc.F:525-593 的 bndcmp 矩阵（init_lbc 里算一次，此后是常量）。
  SpeciesBoundary boundary;
  // minor.F:20 的 `use fields_module,only: tlbc`——**上一时刻**的下边界温度，
  // 界面温度 tni(lev0) 就取它。C++ 里它住在 ThermalWorkspace（由 ReadSource 填、
  // 由 dt 在每步末轮转），所以这里是一个指针而不是拷贝。
  const Surface* tlbc = nullptr;
  // 年积日 1..366（Fortran iday）：eddy_dif>0 时涡扩散背景按日查表。
  int day;
};

// 推进 `state` 里的那个物种场：fcomp 是物种本身（Fortran 的 n2d/n4s/no/ar），
// fcomp_nm 是它的 n-1 层（fields.F 的 *_nm）。两者都读 itp、写 itc。
void AdvanceMinor(const MinorEnvironment& env, const MinorSpecies& species,
                  const MinorSpeciesData& data, MinorScratch* scratch,
                  Field<4>* fcomp, Field<4>* fcomp_nm, State* state);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_MINOR_SPECIES_H_
