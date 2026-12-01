#ifndef TIEGCM_DYNAMICS_ADDIAG_H_
#define TIEGCM_DYNAMICS_ADDIAG_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// addiag.F：由成分得到 N2、平均分子量、数密度、标高和位势。
// 位势最底层 z(1) 取 work->z_lbc。未写入潮汐时 z_lbc 是背景 zbound。
void AddDiagnostics(const DerivedConstants& constants, const Grid& grid,
                    int time_level, int lon0, int lon1, int lat0, int lat1,
                    State* state, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_ADDIAG_H_
