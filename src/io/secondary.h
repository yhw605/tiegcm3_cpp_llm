#ifndef TIEGCM_IO_SECONDARY_H_
#define TIEGCM_IO_SECONDARY_H_

#include <expected>
#include <filesystem>
#include <string>
#include <vector>

#include "domain.h"
#include "field.h"
#include "history_meta.h"
#include "model_time.h"
#include "state.h"
#include "surface.h"

namespace tiegcm {

// Sources of writable secondary-history fields. zg is not in State (it is
// per-latitude scratch in ThermalWorkspace), so it is passed separately; a
// nullptr means the field currently has no producer, matching Fortran's
// "data not associated => def_fsech does not define this variable"
// (nchist.F:2496-2501).
struct SecondarySources {
  const State* state = nullptr;
  const Field<3>* zg = nullptr;
  const Field<3>* qji_tn = nullptr;
  const Field<3>* co2_cool = nullptr;
  const Field<3>* no_cool = nullptr;
  const Field<3>* heating = nullptr;
  const Field<3>* den = nullptr;
  const Field<3>* km = nullptr;
  // QAMIE1/QWIND1 from dyndiag (computed and wired only when AMIE is active,
  // gated by iamie>0 in Fortran; left null otherwise so the writer skips them as
  // "no producer", matching def_fsech).
  const Field<3>* qamie_sec = nullptr;
  const Field<3>* qwind_sec = nullptr;
  // 10 secondary-history fields from amieoutput (excluding DEN_TEC, where Fortran
  // writes an uninitialized array; not reproduced). Same gate as above: left null
  // when AMIE has not run and skipped by the writer.
  const Field<3>* ped_sec = nullptr;
  const Field<3>* hall_sec = nullptr;
  const Field<3>* qjoule_sec = nullptr;
  const Field<3>* work_sec = nullptr;
  const Field<3>* wtot_sec = nullptr;
  const Field<3>* fwindu_sec = nullptr;
  const Field<3>* fwindv_sec = nullptr;
  const Field<3>* famieu_sec = nullptr;
  const Field<3>* famiev_sec = nullptr;
  const Field<3>* fwind_sec = nullptr;
  const Field<3>* famie_sec = nullptr;
  const Field<3>* qjh_tot_sec = nullptr;
  // 6 2D vectors from getamie (present only when AMIE is active; null otherwise
  // and skipped by the writer).
  const std::vector<double>* tiepot = nullptr;
  const std::vector<double>* tieekv = nullptr;
  const std::vector<double>* tieefx = nullptr;
  const std::vector<double>* potg = nullptr;
  const std::vector<double>* ekvg = nullptr;
  const std::vector<double>* efxg = nullptr;
  // Whether dyndiag ran (AMIE active). Master gate for SIGMA1/SIGMA2/QAMIE1/QWIND1:
  // producers state.ped/hall always exist, so null-pointer checks cannot gate them
  // and this flag must be used instead.
  bool dyndiag = false;
  const Surface* bx = nullptr;
  const Surface* by = nullptr;
  const Surface* bz = nullptr;
  const Surface* bmag = nullptr;
  const Surface* cusp = nullptr;
  const Surface* drizzle = nullptr;
  const Surface* alfa = nullptr;
  const Surface* nflux = nullptr;
  const Surface* eflux = nullptr;
  // Magnetic-grid diagnostics. phim2d has length nmlonp1*nmlat; ed1/ed2 have
  // length nmlonp1*nmlat*nmlev with k fastest. Null or empty means not yet
  // available this step (dynamo did not run, or ED1/ED2 not requested).
  const std::vector<double>* phim2d = nullptr;
  const std::vector<double>* ed1 = nullptr;
  const std::vector<double>* ed2 = nullptr;
  // Magnetic-grid currents from current_kq. jqr/kqphi/kqlam have length
  // nmlonp1*nmlat; je1/je2 have the same layout as ed1. Empty means current_kq
  // is disabled.
  const std::vector<double>* jqr = nullptr;
  const std::vector<double>* je1 = nullptr;
  const std::vector<double>* je2 = nullptr;
  const std::vector<double>* kqphi = nullptr;
  const std::vector<double>* kqlam = nullptr;
  // Magnetic geopotential height clamped to h0, in km. Same layout as ed1, with
  // spval at the top level.
  const std::vector<double>* zmag = nullptr;
  // Echo frames precede the physics step. These diagnostics are only associated
  // after newton/dt/lamdas/oplus have run, matching def_fsech ("not defined when
  // data is not associated").
  bool step_fields = false;
};

// Appends any missing mandatory names from input.F:213-220 (preserving the
// caller's order and placing additions at the end). Called by the assembly
// layer; the writer does not alter the requested list on its own.
[[nodiscard]] std::vector<std::string> WithMandatorySecondaryNames(
    std::vector<std::string> names);

// Returns whether name is in the ported registry (producible, or expected to
// warn and skip per Fortran semantics). Fortran addfld silently drops unknown
// names (addfld.F:187-195); C++ follows the same convention: warn once when
// creating the file and skip thereafter rather than erroring (§6.162).
[[nodiscard]] bool KnownSecondaryName(const std::string& name);

// Rank 0 gathers interior grid points at the given time level from all ranks and
// writes one secondary-history frame. Two differences from primary history:
// variables are float32 by default (Fortran sech_nbyte defaults to 4 at
// input.F:1536-1537, and float64 when sech_nbyte=8), and top-level sentinels
// come from the producing kernels (dt/duv/settei write spval at lev1), which the
// writer persists verbatim. The order of names must match across all ranks;
// names without a producer are skipped, and unknown names are errors.
// sech_nbyte must be 4 or 8 (validated at the input layer), controlling variable
// type and slab precision.
std::expected<void, std::string> WriteSecondaryFrame(
    const std::filesystem::path& path, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, ModelTime when,
    const std::vector<std::string>& names, const SecondarySources& sources,
    int time_level, bool new_series, const HistoryNotes& notes = {},
    const LowerBoundaries* lower = nullptr, int sech_nbyte = 4);

}  // namespace tiegcm

#endif  // TIEGCM_IO_SECONDARY_H_
