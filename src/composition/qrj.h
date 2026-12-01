#ifndef TIEGCM_COMPOSITION_QRJ_H_
#define TIEGCM_COMPOSITION_QRJ_H_

#include "constants.h"
#include "solar_spectrum.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// qrj.F。斜柱和 beta9 必须已经写进 work。加热写入 qtotal，电离率一并留下。
// eclipse_factor 非空时按下标 i 乘进 EUV 的 sum1 与 SRC 的 sigchap
// （qrj.F:257、392）。空指针是 doEclipse=.false.，表达式不乘。
void SolarHeating(const DerivedConstants& constants,
                  const SolarSpectrum& spectrum, const State& state,
                  int time_level, int lev0, int lev1, int lon0, int lon1,
                  int lat, double f107, double sfeps, ThermalWorkspace* work,
                  const double* eclipse_factor = nullptr);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_QRJ_H_
