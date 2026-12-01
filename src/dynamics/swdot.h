#ifndef TIEGCM_DYNAMICS_SWDOT_H_
#define TIEGCM_DYNAMICS_SWDOT_H_

#include "constants.h"
#include "filter.h"
#include "grid.h"
#include "state.h"

namespace tiegcm {

// divrg.F：由 un 与 vc = cos(phi)*vn 求水平散度。两者都取 time_level
// （dynamics.F:114-115 传的是 itp，即上一步的风）。un 要有 ±2 的经度晕区，
// vc 还要有 ±2 的纬度晕区——两者都由 AddDiagnostics 之后的晕区交换保证。
//
// w_divrg 按 (k, i) 列主序，槽位 (k-lev0) + nlev*(i-lon0)，长度
// nlev*(lon1-lon0+1)。只有 k = lev0..lev1-1 被写：divrg.F:53 的循环到 lev1-1
// 为止，最底那一层不参与。全局东西端的周期列由 divrg.F:41-49 直接清零。
void Divergence(const DerivedConstants& constants, const State& state,
                int time_level, int lev0, int lev1, int lon0, int lon1, int lat,
                int lon_max, double* w_divrg);

// swdot.F：算 omega 并写进 out->omega 的 output_level。纬度扫描在内部，每条纬圈
// 先 divrg，再自顶向下递推
//   w(lev1) = w_divrg(lev1-1)
//   w(k)    = expzmid*(expzmid*w(k+1) + dz*w_divrg(k)),  k = lev1-1..lev0
// 最后对整个体积调 filter_w。经度晕区不写（Fortran 也不写）。
//
// Fortran 在这里还调 mkdiag_WN（swdot.F:62）算历史里的 WN。那条要落到 addfld
// 的输出机制上，留到 WP6 接历史写出时一起做；它与下面的 CalcWn 是两回事，见
// state.h:62 的说明。
void VerticalVelocity(const DerivedConstants& constants, const Grid& grid,
                      const State& state, int time_level, int output_level,
                      int lev0, int lev1, int lon0, int lon1, int lat0,
                      int lat1, const GlobalRingFilter& filter, State* out);

// calc_wn（advance.F:969）：dynamo 要的中性垂直速度
// wn = 0.5*(omega_k + omega_{k+1})*scht_k，最底一层 lev1 置 0。只在 idynamo>0
// 时调（advance.F:637），E=0 降级配置下用不到。
void CalcWn(const State& state, int time_level, int lev0, int lev1, int lon0,
            int lon1, int lat0, int lat1, State* out);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_SWDOT_H_
