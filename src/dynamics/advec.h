#ifndef TIEGCM_DYNAMICS_ADVEC_H_
#define TIEGCM_DYNAMICS_ADVEC_H_

#include "constants.h"
#include "state.h"

namespace tiegcm {

// 某一纬圈上的平流，数组按 (k, i) 列主序，i 从 lon0 到 lon1。
// 平流速度始终是 state 的 UN/VN；被平流的量是 advected。
void HorizontalAdvection(const DerivedConstants& constants, const State& state,
                         const Field<4>& advected, int time_level, int lev0,
                         int lev1, int lon0, int lon1, int lon_max, int lat,
                         double* hadvec);

// 被平流的量是 TN。
void HorizontalAdvection(const DerivedConstants& constants, const State& state,
                         int time_level, int lev0, int lev1, int lon0, int lon1,
                         int lon_max, int lat, double* hadvec);

// advecv.F:134 读的是 fields_module 的 w(...,itc)，被平流的 TN 却是 itp
// （dt.F:111 传 tn(:,:,lat)）——两个时间层不同，不能共用一个参数。
void VerticalAdvection(const DerivedConstants& constants, const State& state,
                       int advected_level, int omega_level, int lev0, int lev1,
                       int lon0, int lon1, int lon_max, int lat,
                       const double* lower_boundary, double* vertical);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_ADVEC_H_
