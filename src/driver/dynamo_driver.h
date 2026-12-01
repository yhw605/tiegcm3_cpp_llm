#ifndef TIEGCM_DRIVER_DYNAMO_DRIVER_H_
#define TIEGCM_DRIVER_DYNAMO_DRIVER_H_

#include <array>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "dynamo.h"
#include "dynamo_coupling.h"
#include "dynamo_inputs.h"
#include "global_gather.h"
#include "high_lat_potential.h"
#include "state.h"

namespace tiegcm {

class Domain;
class Grid;
class Surface;
struct MagneticGeometry;
struct MagneticGrid;
struct SunLocation;

// Receiver-side staging for PressureCurrent: one full-domain array each for je1/je2
// (nlon*nlat*nlev doubles). Previously reallocated and zeroed every step, causing 18.8 MB
// of wasted writes at np16 (`periodic` element). `boxes/counts/displs` describe each task's
// rectangle; decomposition is fixed within a run, so the box table needs only one Allgather
// on the first step, and sendcounts are looked up thereafter (§6.104).
struct PressureCurrentScratch {
  std::vector<double> local, all;
  std::vector<int> boxes, counts, displs;
  std::vector<int> sendcounts, senddispls, recvcounts, recvdispls;
  int boxes_ready = 0;  // Rank count recorded when caching descriptors; refresh if decomposition changes
  int total = 0;        // sum(counts[p]), length of the receiver-side full-domain staging buffer
  // When non-null, each rank writes its local je block directly into the shared window
  // (nmlev, model levels above extra), skipping the Alltoallv. Provide both pointers together;
  // leave null for np=1 or when no shared window is attached.
  double* je1_nm = nullptr;
  double* je2_nm = nullptr;
  int je_nmlev = 0;
  int je_extra = 0;
};

// Regrid maps and phim3d that must persist across the main loop for DYNAMO=1.
// The solve is full-domain and replicated on every rank: each step first gathers State
// interior points into global fields (parallel/global_gather.h); every rank runs the same
// ESMF routes and linear system to obtain bit-identical phim3d, then writes back potential
// and electric fields to its own model columns (full domain when np=1).
struct DynamoSession {
  DynamoRegrid maps;
  std::vector<double> phim3d;
  std::span<const double> phim3d_view;
  // 2D magnetic potential after high-latitude blending, and (only when secondary history
  // requests ED1/ED2) 3D electric field from pthreed. Indexing matches PthreedOutput:
  // phim2d is (j-1)*nmlonp1+(i-1), ed has k fastest.
  std::vector<double> phim2d;
  std::vector<double> ed1;
  std::vector<double> ed2;
  // Magnetic-grid currents when current_kq is enabled. Empty if not computed on this step.
  std::vector<double> jqr, je13d, je23d, kqphi, kqlam, zmag;
  // Compactly reordered basis functions: dvec/dddarr/be3arr/alatm/zb/bmod are invariant
  // within a run, previously reordered and freshly allocated (~1 MB) every step. Same for
  // the two compact current arrays (9.4 MB allocated per step), where page faults and TLB
  // shootdowns on np16 cost an order of magnitude more than the writes themselves (measured
  // 0.045 s/step on 2026-10-21 just for those two assigns). Moved here to reuse capacity.
  std::vector<double> basis_dvec, basis_dddarr, basis_be3, basis_alatm,
      basis_zb, basis_bmod;
  std::vector<double> je1, je2;
  // Three full-domain intermediates for mag->model levels, capacity reused across steps (see dynamo_coupling.h).
  MagneticToModelScratch mag_to_model;
  // Full-domain staging for gather and current stages, capacity reused across steps
  // (doc 20 §6.102): `geo_global` holds the six gathered global fields; spans inside
  // PrepareDynamoInputs point directly into it, so it must outlive that call.
  std::vector<std::vector<double>> geo_global;
  GlobalGatherScratch gather_scratch;
  PressureCurrentScratch pg_scratch;
  DynamoPrepared prepared_scratch;
  PdynamoOutput pdynamo_scratch;
  PdynamoInput pdynamo_input_scratch;
  // For np=1, use a persistent contiguous process-local buffer (10 segments) to hit the
  // PrepareDynamoInputsSharedInto fast path (batched regrid + 2D cache + zero per-step large allocations).
  std::vector<double> local_ten_buf;
  const Grid* grid = nullptr;
  const Domain* domain = nullptr;
  const MagneticGeometry* geometry = nullptr;
  const MagneticGrid* magnetic_grid = nullptr;
};

struct DynamoForcing {
  double ctpoten = 0;
  double by_imf = 0;
  bool heelis = true;
  // When weimer is true, prescribed holds the already-computed phihm and wei05loc oval.
  // When none is true, high-latitude potential is 0 and the oval still uses aurora_cons (heelis clamp off).
  bool weimer = false;
  bool none = false;
  // getamie has already placed tiepot into amie_phihm. Oval offc still uses aurora_cons,
  // theta0 is replaced by crad, and crit is fixed at 35/40 deg.
  bool amie = false;
  const std::vector<double>* amie_phihm = nullptr;
  std::array<double, 2> amie_crad{};
  const HighLatOutput* prescribed = nullptr;
  bool current_pg = false;
  bool current_kq = false;
  const SunLocation* sun = nullptr;
  // Pre-folding zigm1/zigm2 and mage_ucurrent's nsrhs, mapped to geographic subdomains
  // via mag2geo_2d. Provide all three together; leave null to skip writing.
  Surface* gzigm1 = nullptr;
  Surface* gzigm2 = nullptr;
  Surface* gnsrhs = nullptr;
  // mage_mag2mag: replace the entire phihm field with apotm. Leave null to keep empirical potential.
  const std::vector<double>* gamera_apotm = nullptr;
  double gamera_aurllb_n = 0;
  double gamera_aurllb_s = 0;
  // Copy pre-folding zigm1/zigm2 after the solve for the next step's export_remix.
  // Leave null to skip. Both buffers must be sized for the full magnetic grid.
  std::vector<double>* export_zigm1 = nullptr;
  std::vector<double>* export_zigm2 = nullptr;
};

// define_phim3d: regrid the itp level of source field poten into phim3d. All zeros if potential is zero.
[[nodiscard]] std::expected<DynamoSession, std::string> OpenDynamo(
    const Grid& grid, const Domain& domain, const MagneticGeometry& geometry,
    const MagneticGrid& magnetic_grid, const State& state);

// pefield: write state ex/ey/ez from the current phim3d. Call before the dynamics step.
[[nodiscard]] std::expected<void, std::string> ApplyGeographicElectric(
    const DynamoSession& session, State* state);

// idynamo block: calc_wn, optional magpres_grav, PrepareDynamoInputs, RunPdynamo,
// prepare_phig3d. Leaves phim3d for the next pefield; writes geographic potential to poten's itc level.
[[nodiscard]] std::expected<void, std::string> SolveDynamo(
    DynamoSession* session, const DynamoForcing& forcing, State* state,
    bool magnetic_electric = false);

}  // namespace tiegcm

#endif  // TIEGCM_DRIVER_DYNAMO_DRIVER_H_
