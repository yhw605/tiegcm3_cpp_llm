#ifndef TIEGCM_PARALLEL_GLOBAL_LONS_H_
#define TIEGCM_PARALLEL_GLOBAL_LONS_H_

#include <functional>
#include <span>
#include <utility>

#include "domain.h"
#include "field.h"
#include "grid.h"

namespace tiegcm {

// mp_gatherlons_f3d (mpi.F:2554): gather longitude segments from all tasks in
// the same latitude row onto the leftmost task (rank_lon == 0). Field must be
// allocated as (lev0:lev1, 1:nlon+4, lat0:lat1), i.e., full longitude ring and
// **no** latitude halos. On entry, this task's [lon0,lon1] is valid and other
// slots are undefined; on return, only rank_lon == 0 holds the full 1:nlon+4
// ring, and other tasks' fields are unchanged.
//
// Because the decomposition covers 1..nlon+4 with disjoint segments, rank_lon == 0
// holds the full ring after gathering, including the four periodic points
// (owned by the leftmost and rightmost tasks). This enables filter_w/filter_uv
// to invoke ringfilter directly after gathering.
//
// When ntask_lon == 1, the full ring is already local, so both functions are no-ops.
void GatherLons3d(const Grid& grid, const Domain& domain, int ntask_lon,
                  int lev0, int lev1, Field<3>* field);

// mp_scatterlons_f3d (mpi.F:2666): inverse of GatherLons3d. On entry, rank_lon == 0
// holds the full 1:nlon+4 ring; on return, each task's [lon0,lon1] holds the
// filtered values and other slots are undefined.
void ScatterLons3d(const Grid& grid, const Domain& domain, int ntask_lon,
                   int lev0, int lev1, Field<3>* field);

// Same data as the pair above, but distributes "which latitudes each rank
// computes" across the ntask_lon ranks in a latitude row instead of having the
// leftmost rank compute alone (doc 20 §6.89: ring filtering is called 10x per
// step at np16 while only 1 of 4 longitude tasks computes, receiving and sending
// 1.47 MB each time). Together these two functions perform one Alltoallv in and
// one Alltoallv out:
//   1) `GatherLonsToLatChunks`: each rank sends its own columns x all interior
//      latitudes according to each receiver's latitude chunk, and receives
//      "full ring columns x its own chunk", returning its latitude chunk
//      [sub0, sub1] (uniquely determined by
//      `Distribute1d(1, lat1-lat0+1, ntask_lon, rank_lon)`, with sub1 < sub0 if empty).
//   2) The caller performs the latitude-independent computation on **its own
//      chunk** (ring filtering is independent per latitude, so splitting changes 0 bits).
//   3) `ScatterLonsFromLatChunks`: sends each rank's computed "full ring columns
//      x its own chunk" back by column owner, leaving every rank's
//      [lon0,lon1] x [lat0,lat1] with the computed values.
// Per-rank transfer volume matches `GatherLons3d + ScatterLons3d` (~0.37 MB send
// + ~0.30 MB recv), avoiding the 1.47 + 1.47 MB bottleneck on `rank_lon == 0`.
// Both are no-ops when ntask_lon == 1.
void EnsureGlobalLonsRowComm(const Domain& domain, int ntask_lon);

std::pair<int, int> GatherLonsToLatChunks(const Grid& grid,
                                          const Domain& domain, int ntask_lon,
                                          int lev0, int lev1, Field<3>* field);
void ScatterLonsFromLatChunks(const Grid& grid, const Domain& domain,
                              int ntask_lon, int lev0, int lev1,
                              Field<3>* field);

// If the latitude row supports shared memory and ntask_lon > 1, transfer only
// active_lats into the shared window, split them evenly across ranks in the row
// to invoke fn(lat, slice) in place, then copy back to each rank's longitude
// segment. Returns true on success.
bool FilterActiveLonsShared(
    const Grid& grid, const Domain& domain, int ntask_lon, int lev0, int lev1,
    std::span<const int> active_lats, Field<3>* field,
    const std::function<void(int lat, double* slice)>& fn);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_GLOBAL_LONS_H_
