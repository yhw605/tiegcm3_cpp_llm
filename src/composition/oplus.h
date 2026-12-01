#ifndef TIEGCM_COMPOSITION_OPLUS_H_
#define TIEGCM_COMPOSITION_OPLUS_H_

#include "constants.h"
#include "domain.h"
#include "field.h"
#include "filter.h"
#include "grid.h"
#include "input.h"
#include "state.h"
#include "surface.h"
#include "workspace.h"

namespace tiegcm {

// oplus.F 的移植。O+ 的三维输运在每个物理步里子循环 nstep_sub 次，系数在子循环
// 之外一次算好（oplus.F:17-20 的那次重写就是这个意思），所以这一份代码把
// prep/smooth/iterate/post/calc_terms/filter_op 逐个平移到下面六个函数，循环的
// 嵌套与行号一一对回源码。
//
// 单位与 Fortran 相同（cgs：cm、s、K、高斯、cm^-3）。

// magdyn 的派生磁场按 oplus 需要的下标范围取好的副本，对应 oplus.F:194 的
// `use magfield_module`。Fortran 的 bx/by/bz/bmod2/rlatm/dipmag/sndec/csdec 是
// **整颗地球**的模块量 (nlonp4,-1:nlat+2)，不是任务子域——magdyn 的循环本来就是
// j=1:nlat、i=1:nlon 全网格（magfield.F:122-143），每个任务都有一份。所以这里也
// 按整网格存：内点列 i 落在模型经度 i+2 上，首末两对周期列按 magfield.F:160-178
// 复制，bx/by/bz/bmod2 最外两圈纬行按 magfield.F:145-156 取对跖点、bx/by 变号
//（oplus 的 divb 要 by(i,lat±1)，那两行只有它用到）。
//
// 整个 run 不变（apxparm+magdyn 只做一次），装配一次放在配置层，不进每步的工作区。
// 采样函数在 driver（那里同时看得见磁网格与模型经度的映射，不必给 composition
// 加一条指向上层的依赖）。
struct OplusMagnetic {
  OplusMagnetic() = default;
  explicit OplusMagnetic(const Grid& grid);

  Surface bx, by, bz, bmod2;                   // (1:nlonp4, -1:nlat+2)
  Surface rlatm, rlonm, dipmag, sndec, csdec;  // (1:nlonp4, 1:nlat)
};

// oplus 的持久工作区：oplus.F 里那些跨纬度带、跨子步存活的局部数组，形状逐条对应
// 源码声明——晕区场是 (1:nlevp1, lon0-2:lon1+2, lat0-2:lat1+2)，内点场是
// (1:nlevp1, lon0:lon1, lat0:lat1)。单进程 57 层 × 148 列的位形下一件约 5 MB，
// 全部约 360 MB；Fortran 的 automatic 数组只会更多（oplus 主体一次要 60 件左右），
// 所以这不是新增的开销，只是把它从「每次调用压栈」换成「run 期间常驻」，省掉每步
// 重新触碰一遍页表的代价。
struct OplusScratch {
  OplusScratch(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  // 仅在 np>1 的 IterateOplusCore 或诊断路径里按需分配 tpop/bvel/bdotdh_opj。
  void EnsureIterFields();
  // 仅在显式调用 PrepOplus/IterateOplus（诊断/单测口）时按需分配 35 份诊断 3D 场，
  // 生产 AdvanceOplus 路径永不触发，单成员常驻内存减少 ~180 MB。
  void EnsureDiag();

  int nlevp1 = 0;
  int lon0 = 0;
  int lon1 = 0;
  int lat0 = 0;
  int lat1 = 0;
  bool iter_ready = false;
  bool diag_ready = false;

  // prep_oplus 的二维产物（oplus.F:221-223）。opflux 是它的局部量 phi*a。
  Surface dvb, ubcrhs, lbcrhs, opflux;

  // prep_oplus 的三维产物（oplus.F:226-237）。xiop2p/xiop2d 不在这里——它们是
  // State 的成员，oplus.F:233 的形参位置直接对应 dynamics.F:347-348。
  Field<3> tp, dj, bdotu, op_prod, op_loss;
  Field<3> diffp, diffq, diffr, driftp, driftq, driftr, windp, windq, windr;
  Field<3> p_coeff, q_coeff, r_coeff;

  // prep_oplus 的局部（oplus.F:263-267）。tr/vni 与五个数密度在同一个 k 循环里
  // 一次算完、随后只在内点循环里再读，所以照源码留在晕区形状上。
  Field<3> tr, vni, djbz;
  Field<3> o2_cm3, o1_cm3, he_cm3, n2_cm3, n2d_cm3;

  // prep_oplus 内点循环的局部（oplus.F:251-262）
  Field<3> hdz, hdzi, tp1, djint, tphdz1, tphdz0;
  Field<3> bdotdh_djbz, bdotdh_djbz2, divbz, hdzmbz, hdzpbz;
  Field<3> djint_tphdz0, djint_tphdz1, djint_tphdz0_1, djint_tphdz1_1;
  Field<3> bdotu_m1, bdotu_p1, wii;

  // oplus 主体的子步状态（oplus.F:73-75）
  Field<3> op_sub, optm1_sub, opout_sub, optm1out_sub;
  Field<3> optm1_smooth, optm1_smooth1;

  // iterate_oplus 的局部与产物（oplus.F:753-770）。`explicit` 是 C++ 关键字，
  // 这里叫 explicit_rhs。带晕区的那几件是 bdotdh 与 vdotn_h 要读 i±1/lat±1；
  // bdotdh_op/bdotdh_diff 只写内部格点（Fortran 的 ans 就是这个形状）。
  // `uii/vii/dbdotdh_opjdz/bdzdvb_op` 曾经在这里有四件整场数组，现在它们是
  // 显式项那一趟循环里的局部量（除该段外无人读；20 号 §6.87）。
  Field<3> tpop, bvel, dtpopdz, diffj, bdotdh_opj, opb;
  Field<3> diffexp, vdotn_h, bdotdh_bvel;
  Field<3> bdotdh_op, bdotdh_diff, explicit_rhs;

  // AdvanceOplus 跨子步复用的已分解三对角系数（1/w1 与 w2 = c/w1）。
  Field<3> tri_inv_w1, tri_w2;
};

// 一次 oplus 调用的环境。lev0/lev1 不在这里：dynamics.F:351 传的就是
// 1,nlevp1，六个子程序一律按整个垂直柱走，没有别的取值。
struct OplusEnvironment {
  const DerivedConstants& constants;
  const Grid& grid;
  const Domain& domain;
  int ntask_lon = 1;
  int ntask_lat = 1;
  // input.F 的 NSTEP_SUB（子步数）与那七个 O+ 的 namelist 键（含 COLFAC）。
  int nstep_sub = 1;
  IonosphereSpec ionosphere;
};

// bdotdh（oplus.F:1069-1104）：ans = scale·phi 的 (B(H)·DEL(H))，中心差分要 phij
// 的 i±1 与 lat±1，所以输入带晕区、输出只写内部格点（Fortran 的 ans 声明就是
// (lev0:lev1,lon0:lon1,lat0:lat1)）。scale 对应 oplus.F:818 传表达式 `2.*tpop` 时
// Fortran 自己复制出来的那份临时量——乘的是 2 的幂，任何一位舍入都不变。
void Bdotdh(const OplusEnvironment& env, const OplusMagnetic& magnetic,
            const Field<3>& phij, Field<3>* ans, double scale);

// prep_oplus（oplus.F:170-637）：一个物理步算一次、十个子步共用的全部系数。写
// scratch 的系数与中间量，以及 state 的 xiop2p/xiop2d（oplus.F:497-511）。
void PrepOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
               const ThermalWorkspace& work, OplusScratch* scratch,
               State* state);

// smooth_oplus（oplus.F:639-708）：对 optm1_sub 的 optm1_smooth 做两次 Shapiro
// 平滑（先纬度、后经度），衰减系数是 shapiro/nstep_sub。
void SmoothOplus(const OplusEnvironment& env, OplusScratch* scratch);

// iterate_oplus（oplus.F:710-963）：显式项 + 三对角求解，得到一个子步的
// opout_sub。读 state 的 ui/vi 与 scht(itp)，写 scratch 的 diffj/diffexp/
// vdotn_h/bdotdh_bvel/bdotdh_*。
void IterateOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
                  const State& state, OplusScratch* scratch);

// calc_terms（oplus.F:1106-1205）：只在最后一个子步调一次，产出 state 的
// fe/fn。其余的项（wd/fa/dopdt/三个 sum）是给 addfld 的分解诊断，WP6 再接。
// xnmbar 读 itp，与 dynamics.F:325-351 那批输入同一时间层级。
void CalcTerms(const OplusEnvironment& env, const OplusMagnetic& magnetic,
               OplusScratch* scratch, State* state);

// post_oplus（oplus.F:965-1067）：O+ 的光滑下限、非负钳制与时间平滑。写回
// scratch 的 opout_sub/optm1out_sub。
void PostOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
               OplusScratch* scratch);

// oplus（oplus.F:26-168）：一次物理步。入口把 op/op_nm 的 itp 层（含晕区）搬进
// 子步状态，循环 nstep_sub 次，出口写 state 的 op/op_nm 的 itc 层（含晕区，
// oplus.F:159-166）。op_filter 是 filter_op 要的整圈经度环滤波（order 3、
// kOplus），与 dt/duv 用的是同一个注入机制。
void AdvanceOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
                  const GlobalRingFilter& op_filter,
                  const ThermalWorkspace& work, OplusScratch* scratch,
                  State* state);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_OPLUS_H_
