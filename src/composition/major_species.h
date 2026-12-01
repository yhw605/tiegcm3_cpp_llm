#ifndef TIEGCM_COMPOSITION_MAJOR_SPECIES_H_
#define TIEGCM_COMPOSITION_MAJOR_SPECIES_H_

#include <functional>
#include <span>
#include <vector>

#include "comp_o2o.h"
#include "constants.h"
#include "domain.h"
#include "filter.h"
#include "grid.h"
#include "qinite.h"
#include "state.h"
#include "surface.h"
#include "workspace.h"

namespace tiegcm {

// comp（comp.F:2-1048）加它的两个附属子程序 advecl（1050-1076）与 filter_o2o
//（1078-1158）：主成分 O2/O/He 的隐式化学—扩散联立求解。
//
// 与 minor 的同一件事、两种形状：minor 给每个物种解一条独立的三对角，comp 给三个
// 主成分解一个 3×3 **块**三对角——化学（fs 那张矩阵）把 O2/O/He 耦在同一个块里，
// 所以不能逐个物种拆开解。求解是 Fortran 在 comp.F:358-755 里手写的 Thomas 扫描，
// 不是 blktri（那是 duv 的 2×2 版本，在 numerics/block_tridiagonal.cc）。
//
// 这一份只实现降级位形那一条分支，两个开关都写死：
//   · calc_helium=0 —— 非逃逸氦通量关掉（comp.F:129-131 的 flx_he=0），步末把
//     he_upd/henm_upd 钳回 pshelb（comp.F:923-926）。顶层外逸通量修正照搬，每一项
//     都乘这个 0。
//   · calc_helium=1 —— 先按 comp.F:106-115 组 flx_arg，再调用 helium_laplacian
//     （laplacian.F 的谱方法）。步末不再钳回 pshelb。系数网格与模式网格不一致时
//     由调用方拒绝，这里不自己做 interp2d。
//   · enforce_n2=false —— comp.F:990-1015 那段 N2 的对数外推整块不执行，形参表里
//     的 xnmbar 于是**一个都没被读**（全树只有那三行用它）。这是一条可判的性质，
//     测试照它下了断言：改 xnmbar，输出必须逐位不动。
//
// 时间层与 dynamics.F:960-978 逐条一致：tn/o2/o1/he/o2_nm/o1_nm/he_nm/w/mbar 全读
// itp，hdo2/hdo1/hdhe 是 hdif3 本步写的三维量，fs 是 comp_o2o 本步写的系数；输出
// 写 o2/o1/he 与它们的 *_nm 在 itc，**只写 lon0:lon1×lat0:lat1**——Fortran 的
// mp_periodic_f3d 对 o2_upd/o1_upd 那两行是注释掉的（comp.F:961-965），晕区留给
// 下一步的 advance.F:501-502 补，所以这里也不碰晕区。唯一的例外是步末那次
// `he_upd = pshelb`：它是整数组操作，连晕区与顶层一起写（comp.F:923-926）。

// comp 的一次推进所需的全部暂存。三件 upd 场是 filter_o2o 与时间平滑之间的唯一
// 跨纬度状态（Fortran 直接在国家数组上做，那里的形状含晕区；环滤波只读写
// lon0:lon1×lat0:lat1，所以这个不带晕区的形状等价）。
struct MajorSpeciesScratch {
  MajorSpeciesScratch(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  Field<3> o2_upd;  // (k, i, lat)，解出来、还没滤波的 O2
  Field<3> o1_upd;
  Field<3> he_upd;

  // 装配好的块三对角系数（comp.F:497-659 结束后的 pk/qk/rk/fk：下边界已经折进
  // qk/fk 并把 pk 清零，上边界已经按比率把 rk 折进 qk 再把 rk 清零）。Fortran 里
  // 它们是按层覆写的标量槽，不留副本；这里存一份**只**为了单测能把同一套系数拼成
  // 稠密矩阵直接解一遍，与 Thomas 扫描对照——那是唯一能独立验证扫描本身（km/kp
  // 交替、gama/zz 的递推、顶层 upd=0 的播种与比率闭合）的办法。
  // 它是逐纬度覆写的，所以调用结束之后剩下的那一格是**最后一个纬度**的系数。
  //
  // 拷贝这三份的形状 (k,i,isp,m) 让每次写入跨 57 个 double 的步长，主高度循环里
  // 光搬它就占掉 ~18% 的时间，而模式推进一个也不读它。所以默认不写：只有要拼稠密
  // 矩阵的单测把它置成 true。
  Field<4> block_p;  // (k, i, row, col)
  Field<4> block_q;
  Field<4> block_r;
  Field<3> block_f;  // (k, i, row)
  bool keep_blocks = false;

  // 跨步复用的工作缓冲，避免每步/每层频繁分配与清零。
  Field<4> gama;
  Field<3> zz, upd, diff_fac, eddyp, eddyq, eddyr;
  Field<4> ak;
  Field<3> ep, pk, qk, rk, wkm1, fk, wkv1, ps0;
  Surface flx_he_field, flx_arg;
  std::vector<double> wks1, wks3, wks4, embar0, dfactor, flx00, alpha22,
      alpha23, alpha32, alpha33, wsp_a, wsr_a, wsq_a, epm, epp, flx_he;
  std::vector<double> o2_advec, o1_advec, he_advec, o2nm_smooth, o1nm_smooth,
      henm_smooth, fscol;
  std::vector<double> g_ek, g_ek1, g_tn0, g_tn1, g_o20, g_o21, g_o10, g_o11,
      g_he0, g_he1;
  std::vector<double> n2col, xncol, zpcol;
};

// 推进主成分所需的外部信息。与 MinorEnvironment 同一套注入：环滤波与晕区交换由
// 编排层给，composition 不碰 MPI。
struct MajorSpeciesEnvironment {
  const DerivedConstants* constants;
  const Grid* grid;
  const Domain* domain;
  int ntask_lon = 1;
  int ntask_lat = 1;
  // filter_o2o 要的整圈经度收集。comp.F:1132 传的是 ringfilter(fik,lev0,lev1,
  // **1**,'O2O',j)——阶数是 1，不是 dt/duv/minor 那个 3。这是本轮新立的判定项，
  // 写成 3 不会报错，只会把 O2/O1 的极区噪声多压掉两阶。
  GlobalRingFilter filter;
  // lbc.F:525-593 的 bndcmp 矩阵，comp.F:19 的 `use lbc,only: b,fb,pshelb`。
  SpeciesBoundary boundary;
  // comp.F:20 的 tlbc（上一时刻的下边界温度）。它进三处：diff_fac 的 k==lev0 分支、
  // ep(i,ihe) 下边界那一项的热扩散、以及 wks1 的 (t00/tlbc)^0.25。
  const Surface* tlbc = nullptr;
  // calc_helium=1 时 helium_laplacian 把 flx_arg 变成 flx_he。为假时不调用，
  // 通量保持 0，步末仍把氦钳回 pshelb。
  bool calc_helium = false;
  std::function<void(const Surface& arg, Surface* out)> helium_laplacian;
  // 年积日 1..366（Fortran iday）：eddy_dif>0 时涡扩散背景按日查表。
  int day;
  // N2 高层对数外推（input.physics.enforce_n2，缺省 false 即 Fortran 缺省）。
  bool enforce_n2 = false;
};

void AdvanceMajorSpecies(const MajorSpeciesEnvironment& env,
                         const MajorChemistry& fs, MajorSpeciesScratch* scratch,
                         const ThermalWorkspace& work, State* state);

// enforce_n2 的列内核（comp.F:990-1015），供单测直接验证公式，生产路径走
// AdvanceMajorSpecies。n2 是钳位后的列内值，就地改写；xnmbar/zpmid 与 n2
// 同下标（0-based，即 k-lev0）；dz 是对数层距。
void EnforceN2Column(std::span<double> n2, std::span<const double> xnmbar,
                     std::span<const double> zpmid, double dz, double rinv,
                     int lev0, int lev1);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_MAJOR_SPECIES_H_
