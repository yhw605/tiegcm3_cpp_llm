#ifndef TIEGCM_PARALLEL_HALO_H_
#define TIEGCM_PARALLEL_HALO_H_

#include <expected>
#include <initializer_list>
#include <string>

#include "domain.h"
#include "state.h"

namespace tiegcm {

// Fill the +/-2 halo of the itp time level; interior points remain unchanged.
// Order matches pole, bndlats, and bndlons in advance, followed by periodic longitude points.
std::expected<void, std::string> FillHalos(const Grid& grid,
                                           const Domain& domain, int ntask_lon,
                                           int ntask_lat, State* state);

// Same as above, but exchanges only the fields listed in `only` (all must be in the FieldsOf table).
// The second halo exchange refreshes only the fields just written by AddDiagnostics; other fields retain their previous halos.
std::expected<void, std::string> FillHalos(
    const Grid& grid, const Domain& domain, int ntask_lon, int ntask_lat,
    State* state, std::initializer_list<Field<4>*> only);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_HALO_H_
