#ifndef TIEGCM_COMPOSITION_GLOBAL_FILTER_H_
#define TIEGCM_COMPOSITION_GLOBAL_FILTER_H_

#include "constants.h"
#include "domain.h"
#include "filter.h"
#include "grid.h"

namespace tiegcm {

// Communication wrapper for filter_w (swdot.F:109-133) and filter_uv (duv.F:908):
// GatherLons3d collects full longitude circles to the leftmost task in each latitude
// row, only rank_lon == 0 calls RingFilterAllLatitudes, and ScatterLons3d scatters back.
//
// Placed in composition because it needs both parallel's communication primitives and
// dynamics's ring filter, whereas dynamics cannot touch MPI and parallel cannot see
// dynamics. The callback reads level and latitude ranges from the field's own
// Origin/Extent, so filter_w (1..nlevp1) and filter_uv (1..nlev) share one implementation.
//
// The returned lambda captures constants/grid/domain by reference, so they must
// remain alive while it is invoked.
[[nodiscard]] GlobalRingFilter MakeGlobalRingFilter(
    const DerivedConstants& constants, const Grid& grid, const Domain& domain,
    int ntask_lon);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_GLOBAL_FILTER_H_
