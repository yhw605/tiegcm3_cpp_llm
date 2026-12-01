#ifndef TIEGCM_DYNAMICS_RINGFILTER_H_
#define TIEGCM_DYNAMICS_RINGFILTER_H_

#include "constants.h"
#include "field.h"
#include "grid.h"

namespace tiegcm {

// ringfilter.F:33/93 里 `trim(name)=='OPLUS'` 选中的重构方式。OPLUS 用分段二次
// （oplus.F:1261），其余调用点（filter_w、filter_uv、dt 的 TN、comp_o2o 的 O2O、
// minor）都用分段线性。
enum class RingFilterKind { kLinear, kOplus };

// 对一整条纬圈做极区分块滤波。f 的范围是 (lev0:lev1, 1:nlon+4, lat0:lat1)，
// 只读写 lat 那一行；经度 1、2 与 nlon+3、nlon+4 是周期点，由本函数在结尾按
// ringfilter.F:154-156 写回，所以调用方不必事先填。
//
// 流程是 ringfilter.F 的三步：截到 order 阶的 Fourier 级数当作纬向平均 wm，
// 把偏差 fx = f - wm 按 chunk_array 分成 nchnk 块取均值，再用相邻块的加权均值
// 重构成分段函数，最后 f = fx + wm。因此**纬向平均被保留**，被压掉的是块内的
// 格点尺度噪声。
//
// lat 在 nlat_filter 圈外时 DerivedConstants::FilterChunks 返回 0，本函数原样
// 返回——这正是 ringfilter.F:38 那句 `if (nchnk == 0) return`。
//
// order 只有 1 和 3 两种取值，都远小于 nlon，所以 ringfilter.F:40 的
// `order >= nlon` 停机分支不会触发，这里不实现。
void RingFilter(const DerivedConstants& constants, const Grid& grid,
                Field<3>* f, int lev0, int lev1, int lat, int order,
                RingFilterKind kind);

// 对单条纬圈连续切片 (nlev × (nlon+4), 层最快) 原地做极区分块滤波，
// 供共享内存路径直接滤 `sh` 而免去整行搬进搬出。
void RingFilterSlice(const DerivedConstants& constants, const Grid& grid,
                     double* slice, int lev0, int lev1, int lat, int order,
                     RingFilterKind kind);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_RINGFILTER_H_
