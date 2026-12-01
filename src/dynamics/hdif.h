#ifndef TIEGCM_DYNAMICS_HDIF_H_
#define TIEGCM_DYNAMICS_HDIF_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// hdif.F 的三步。Fortran 在 hdif1 之后交换 fkmh（hdif.F:101-102），在 hdif2
// 之后交换六个 kld*（hdif_bndlatlons，hdif.F:294-330），两处都由调用方做，
// 内核不碰 MPI。三步之间的交换不可省：hdif2 读 fkmh 到 lat1+2、hdif3 读 kld*
// 到 lon0-2 与 lon1+2，都在本任务算不出来的晕区上。
//
// 单进程时两个交换都是空操作（见 ExchangeHalo3d），所以这三步与 Fortran 的
// 单进程退化路径逐位一致。

// hdif1：由中性风与 mbar/tn_nm 求 fnrh 与 fkmh。
void DiffusionCoefficients(const DerivedConstants& constants,
                           const State& state, int time_level, int lev0,
                           int lev1, int lon0, int lon1, int lat0, int lat1,
                           ThermalWorkspace* work);

// hdif2：由 fkmh/fnrh 和风、温度、成分的晕区值求六个水平扩散系数 kld*。
void DiffusionTerms(const DerivedConstants& constants, const State& state,
                    int time_level, int lev0, int lev1, int lon0, int lon1,
                    int lat0, int lat1, ThermalWorkspace* work);

// hdif3：由 kld* 与 fnrh、cp 求通量 hd*。
void DiffusionFluxes(const DerivedConstants& constants, int lev0, int lev1,
                     int lon0, int lon1, int lat0, int lat1,
                     ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_HDIF_H_
