#ifndef TIEGCM_IO_SOURCE_H_
#define TIEGCM_IO_SOURCE_H_

#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "domain.h"
#include "input.h"
#include "model_time.h"
#include "state.h"
#include "surface.h"

namespace tiegcm {

// Six lower-boundary surfaces from the source history, corresponding to
// tlbc/ulbc/vlbc/tlbc_nm/ulbc_nm/vlbc_nm allocated by init_lbc (fields.F:175-176)
// and read by rdlbc (nchist.F:816-828). They are not optional: dt uses tlbc and
// duv uses tlbc_nm as the bottom interface temperature, and chapman uses tlbc to
// populate ti(1,:). If missing, ti=0 makes chapman's rtrp=sqrt(rp*gamma/ti) become
// inf, which multiplied by 0 from the large-SZA asymptotics produces NaN -- blowing
// up the bottom level of sco2/sco1/scn2, then qrj's qo2p/qn2p/qnp/qnop, and
// causing elden to write NaN into ne/nplus/o2p.
struct SourceBoundaries {
  Surface* tlbc = nullptr;
  Surface* ulbc = nullptr;
  Surface* vlbc = nullptr;
  Surface* tlbc_nm = nullptr;
  Surface* ulbc_nm = nullptr;
  Surface* vlbc_nm = nullptr;
};

// Longitude column mapping for lower-boundary surfaces: maps model column i
// (1..nlon+4, including periodic columns) to its 0-based column index in the file.
// The source history's lon dimension has only nlon columns, storing model columns
// 3..nlon+2 -- Fortran's rdlbc uses the legacy F77 interface nf_get_vara_double
// with 1-based start, so start_3d(1)=lonbeg-2=1 corresponds to 0-based column 0
// (nchist.F:912-927; the write side wrfsech follows nchist.F:3726 "write only
// 3:nlonp2 to exclude periodic points"). Model columns 1, 2 and nlon+3, nlon+4
// are periodic copies obtained by wraparound, matching mp_periodic_f2d in
// rdsource.F:120-140.
//
// Isolated as its own function because data alone cannot catch an off-by-one here:
// all six surfaces in our source history are constant (TLBC/TLBC_NM=181 K,
// ULBC/VLBC=0), so changing 3 to 2 or 4 would still match point-by-point. The
// mapping itself must be pinned directly.
[[nodiscard]] int SourceBoundaryColumn(int model_lon, int nlon);

// Read the 4D prognostic fields at source_start from the source history into the
// itp level of interior grid points, and read the six lower-boundary surfaces into
// boundaries. Missing 4D variables stay 0; any missing surface is an error because
// a missing surface triggers the NaN chain above instead of a benign zero default.
// Halo points are not filled.
//
// boundaries are populated equivalently to Fortran without MPI: Fortran reads
// each task's longitude slice and exchanges periodic columns via mp_periodic_f2d
// (rdsource.F:120-140); since these six surfaces have only nlon*nlat values total,
// every task reads the full circle and maps every column (including periodic ones)
// via gindex = (i - 3) mod nlon.
//
// physics is required because it mirrors two gates in the Fortran reader:
//   - rdf4d (nchist.F:1053-1070) zeroes POTEN when dynamo<=0 and zeroes HE/HE_NM
//     when calc_helium<=0 without reading them from file;
//   - readsource (rdsource.F:178-183) then checks whether he is still all
//     field_initval (0, fields.F:24) and clamps both he and he_nm to
//     pshelb=0.1154e-5 (lbc.F:36) across the whole array (both time levels and halos).
// Since the final helium value is determined by step 2, the implementation only
// clamps without pretending to suppress reads; POTEN only has step 1. Without
// step 2, top levels in degraded configurations retain excess helium: helium has
// the largest weights in cpktkm (5/4 for cp, 299 for kt), skewing cp/kt by up to
// 1.4x above 350 km (while km masks this because all four coefficients are similar).
//
// argon_glbm is the column profile needed by the third fallback in rdsource.F:165-172
// (29-point table interpolated to model interface heights via comp_ar.F:111-121).
// After reading, Fortran checks all(ar==field_initval): if AR is absent (or all 0),
// this profile fills both AR and AR_NM. The io layer does not depend on composition,
// so the caller computes and passes it in; an empty span skips this fallback --
// production paths must provide it, and tests may omit it only when the source file
// is known to include AR. The same site also replicates N2D_NM <- N2D
// (rdsource.F:156-160) and the "replace only if all-zero" semantics of HE <- pshelb.
std::expected<void, std::string> ReadSource(
    const std::filesystem::path& path, ModelTime source_start,
    const PhysicsSpec& physics, const Grid& grid, const Domain& domain,
    State* state, const SourceBoundaries& boundaries,
    std::span<const double> argon_glbm = {});

}  // namespace tiegcm

#endif  // TIEGCM_IO_SOURCE_H_
