#ifndef TIEGCM_PARALLEL_GLOBAL_GATHER_H_
#define TIEGCM_PARALLEL_GLOBAL_GATHER_H_

#include <functional>
#include <vector>

#include "domain.h"
#include "grid.h"

namespace tiegcm {

// Gather the "model interior" of a distributed field into a compact global array,
// giving every rank a complete copy.
// Regridding and solving in dynamo (DYNAMO=1) are global: each step first
// gathers the active State fields globally so all ranks compute bit-identical
// results via the same ESMF routing / linear system.
//
// Interior: longitude i=max(3, Lon0)..min(nlon+2, Lon1), latitude j=Lat0..Lat1.
// Output: nlev x nlat x nlon, row-major [((j-1)*nlon + (i-3))*nlev + (k-1)],
// matching dynamo_driver's PackGeographic layout (compact i=1 <-> model i+2).
[[nodiscard]] std::vector<double> GatherGlobal3d(
    const Grid& grid, const Domain& domain, int nlev,
    const std::function<double(int k, int i, int j)>& at);

// 4D field accessor at a specified time level; caller wraps it into `at` above.
[[nodiscard]] std::vector<double> GatherGlobal4d(
    const Grid& grid, const Domain& domain, int nlev, int time_level,
    const std::function<double(int k, int i, int j, int level)>& at);

// Full grid with halos: longitude i=1..nlon+4 (including periodic columns at both
// ends), latitude j=0..nlat+1 (including polar rows), output
// [((j)*nlonp4 + (i-1))*nlev + (k-1)]. Horizontal differences in magpres_grav
// read i+/-1 and j+/-1 using this ring (see electrodynamics/magpres.h indexing).
//
// Ownership: longitude tasks split 1..nlon+4 by Domain's [Lon0,Lon1]; row 0
// belongs to the southernmost latitude task and row nlat+1 to the northernmost.
// These cells reside in the owner's storage (halos are filled by FillHalos;
// unfilled 3D quantities stay 0 from construction), so np=1 and np>1 read
// identical values.
[[nodiscard]] std::vector<double> GatherGlobalHalo3d(
    const Grid& grid, const Domain& domain, int nlev,
    const std::function<double(int k, int i, int j)>& at);

[[nodiscard]] std::vector<double> GatherGlobalHalo4d(
    const Grid& grid, const Domain& domain, int nlev, int time_level,
    const std::function<double(int k, int i, int j, int level)>& at);

// Deliver the full array only to `root`: all ranks participate, but only `root`
// allocates the global-sphere array and scatters cells into it.
// In dynamo gathers, "sending six fields to everyone" dominates the cost, yet
// under np16 most ranks do not use a given field at all (regridding is partitioned
// by rank; see the `owns` rules in electrodynamics/dynamo_inputs).
void GatherGlobal3dToRoot(const Grid& grid, const Domain& domain, int nlev,
                          const std::function<double(int k, int i, int j)>& at,
                          int root, std::vector<double>* out);

void GatherGlobal4dToRoot(
    const Grid& grid, const Domain& domain, int nlev, int time_level,
    const std::function<double(int k, int i, int j, int level)>& at, int root,
    std::vector<double>* out);

// Single Alltoallv performing root-partitioned global gathers for multiple
// geographic fields. The two ToRoot variants above require one collective per
// field (13-16 collectives for six fields at np16): each involves all ranks with
// only root receiving, serializing them and forcing mutual waits. Here the byte
// volume stays the same (each field is sent only to the roots that need it),
// while the collectives are merged into one and scattering is amortized across
// recipients.
struct GlobalFieldWants {
  // Reads one cell in model indexing; 3D fields ignore `level`.
  std::function<double(int k, int i, int j, int level)> at;
  int level = 0;
  std::vector<int> roots;  // Ranks that need a full-domain copy of this field
};
// out[f] is populated only when wants[f].roots contains this rank (compact
// global layout, bit-identical to what GatherGlobal3dToRoot delivers to root),
// and left empty otherwise.
//
// Scratch buffers are reused across steps: allocating destinations + send/recv
// staging for six global fields every step costs ~36 MB, where page faults and
// TLB shootdowns cost more than the writes themselves (same reason as basis_*
// in DynamoSession). Destinations are no longer pre-zeroed -- sender boxes
// tile i=1..nlon x j=1..nlat completely so every cell is overwritten; zeroing is
// only done once if tiling is incomplete (decomposition change or overlap).
struct GlobalGatherScratch {
  std::vector<double> pack, stage, local;
  std::vector<int> scount, sdisp, rcount, rdisp, boxes, blk, nneed;
  // Cached descriptor: remains valid as long as decomposition, field count, and
  // level count do not change, so `MPI_Allgather(corners)` runs only once per
  // run. `tiles` determines whether the destination needs that one-time zeroing.
  int ready = 0;
  int ready_nf = 0;
  int ready_nlev = 0;
  int ts = 0;
  int tr = 0;
  bool tiles = false;
};

void GatherGlobalFieldsToRoots(const Grid& grid, const Domain& domain, int nlev,
                               const std::vector<GlobalFieldWants>& wants,
                               GlobalGatherScratch* sc,
                               std::vector<std::vector<double>>* out);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_GLOBAL_GATHER_H_