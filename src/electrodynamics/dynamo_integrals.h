#ifndef TIEGCM_ELECTRODYNAMICS_DYNAMO_INTEGRALS_H_
#define TIEGCM_ELECTRODYNAMICS_DYNAMO_INTEGRALS_H_

#include <algorithm>
#include <expected>
#include <string>
#include <vector>

namespace tiegcm {

// pdynamo field-line integration chain (fieldline_integrals + complete_integrals
// from `pdynamo.F`).
//
// Inputs are 3D/2D fields already regridded onto magnetic coordinates (outputs of
// `dynamo_inputs`/`magdyn`/`lamdas`, corresponding to checkpoints 8e/8f); outputs
// are zigm11/zigm22/zigmc/zigm2 fed to 8i-1 `AssembleDynamoCoefficients` (plus
// rim1/rim2 for 8i-4 rhspde and zigm1 for MAGE coupling), all on the full
// magnetic grid (nmlonp1 x nmlat), folded onto the northern hemisphere and periodic.
//
// This port is in **serial/global** form: original Fortran distributes the
// magnetic grid across MPI subdomains, where `mp_mageq_jpm1`/`mp_magpole_2d`/
// `mp_mag_foldhem`/`mp_mag_periodic_f2d` simply fetch/fold/wrap across
// subdomains; on global arrays they reduce to direct indexing (see .cc).
// mage_ucurrent and mag2geo_2d do not enter the potential solve. Currents are
// handled by MageNeutralCurrent in current_density, and the three geographic
// fields are written out by dynamo_driver using the existing mag->geo route.
//
// Indexing convention: 1-based i=1..nmlonp1 (longitude, col nmlonp1 = col 1
// periodic), j=1..nmlat (j=1 south pole, j=nmlath=(nmlat+1)/2 magnetic equator,
// j=nmlat north pole), k=1..nmlev (levels starting from mlev0).

// Magnetic-latitude row window: when np>1, the seven 3D magnetic fields and
// `zpot_mag` hold only the rows this rank actually reads instead of all 97
// rows -- a full-domain copy incurs 27.8 MB of memset/page faults per step,
// measured at 0.02 s per rank (`x_scatter` in doc 20, sec 6.61). Window =
// magnetic latitude band `[j_first, j_first+j_band-1]`, with the equatorial
// row appended as the last row (`eq_slot`) when it falls outside the band.
// Default construction is **full-domain identity** (serial and unit tests).
struct MagWindow {
  int j_first = 0;   // 0 = full-domain identity
  int j_band = 0;    // number of rows in band
  int eq_slot = -1;  // row index of out-of-band equatorial row; -1 = in-band (or N/A)

  [[nodiscard]] int rows() const {
    return j_first == 0 ? 0 : j_band + (eq_slot >= 0 ? 1 : 0);
  }
  // Row index (0-based) in the window for 1-based j. Out-of-band equator uses eq_slot.
  [[nodiscard]] int slot(const int j, const int jeq) const {
    if (j_first == 0) return j - 1;
    if (eq_slot >= 0 && j == jeq) return eq_slot;
    return j - j_first;
  }
};

// All inputs to fieldline_integrals + complete_integrals.
struct DynamoIntegralInput {
  int nmlat = 0;            // 3*2^nres+1
  int nmlon = 0;            // 5*2^(nres-1)
  int nmlev = 0;            // number of levels = mlev1-mlev0+1 (>=2)
  double r0 = 0.0;          // R_E + h0 (magnetic radius at reference height, km)
  double re = 0.0;          // Earth radius (km)
  bool current_pg = false;  // whether to add pressure-gradient currents je1pg/je2pg

  std::vector<double> ylatm;  // nmlat: magnetic latitude (rad)

  // 3D magnetic fields, row-major [(slot(j)-1... see mag_window)*nmlonp1+(i-1)]*nmlev + (k-1):
  // row index is given by `mag_window`, defaulting to full-domain identity, and
  // holding only the rows read by this rank when np>1.
  MagWindow mag_window;
  std::vector<double> ped_mag;     // sigma_p
  std::vector<double> hal_mag;     // sigma_h
  std::vector<double> adotv1_mag;  // u_e1 (eastward wind x B term)
  std::vector<double> adotv2_mag;  // u_e2
  std::vector<double> zpot_mag;    // geopotential height (rrm = re + zpot_mag)
  std::vector<double> je1pg_mag;   // pressure-gradient current (used when current_pg)
  std::vector<double> je2pg_mag;

  // 2D magnetic geometry, row-major (j-1)*nmlonp1+(i-1).
  std::vector<double> sini_mag;    // sin I_m
  std::vector<double> adota1_mag;  // d_1^2/D factor
  std::vector<double> adota2_mag;  // d_2^2/D factor
  std::vector<double> a1dta2_mag;  // d_1*d_2/D factor
  std::vector<double> be3_mag;     // B_e3

  // Magnetic equator values, row-major (i-1)*nmlev+(k-1).
  std::vector<double> ped_meq;
  std::vector<double> hal_meq;
  std::vector<double> adotv1_meq;
  std::vector<double> adotv2_meq;
  std::vector<double> je1pg_meq;
  std::vector<double> je2pg_meq;

  // corfac scaling coefficients for complete_integrals (consdyn, checkpoints 8d/8e), length nmlat.
  std::vector<double> rcos0s;  // cos(theta_0)/cos(theta_a)
  std::vector<double> dt1dts;  // d theta_1 / d theta_s
};

// Seven 2D fields, each (nmlonp1 x nmlat) row-major [(j-1)*nmlonp1+(i-1)].
struct DynamoIntegralFields {
  std::vector<double> zigm11;  // Sigma_phiphi / |sin I_m|
  std::vector<double> zigm22;  // Sigma_lambdalambda * |sin I_m|
  std::vector<double> zigmc;   // Sigma_c
  std::vector<double> zigm2;   // Sigma_h
  std::vector<double> rim1;    // K_(m phi)^D / |sin I_m|
  std::vector<double> rim2;    // +-K_(m lambda)^D
  std::vector<double> zigm1;   // int sigma_p ds (for MAGE coupling)

  // Two sets of values cached by complete_integrals (reused by rhspde,
  // corresponding to pdynamo module arrays feq_jpm1/fpole_jpm2). Field order
  // f=1..7 is as above (zigm11, zigm22, zigmc, zigm2, rim1, rim2, zigm1).
  // feq_jpm1: nmlonp1*2*7, [((i-1)*2+(b-1))*7+(f-1)]; b=1 mag equator+1,
  //   b=2 equator-1 (raw fieldline values before corfac/folding); col nmlonp1 = col 1 (periodic).
  std::vector<double> feq_jpm1;
  // fpole_jpm2: nmlonp1*4*7, [((i-1)*4+(b-1))*7+(f-1)]; b=1:j2, 2:j3,
  //   3:j(nmlat-1), 4:j(nmlat-2) (sampled after corfac scaling).
  std::vector<double> fpole_jpm2;
};

// Integrate along field lines (per hemisphere, per latitude), then fill
// equator/pole values, apply corfac scaling, fold N/S hemispheres, enforce
// periodicity, and flip sign of northern-hemisphere zigmc. Returns error string
// on failure (e.g., dimension mismatch).
// When before_fold is non-null, copies the seven 2D fields out before N/S
// folding. noso_coef in current.F90 reads this copy (the gather at
// pdynamo.F:1613 occurs before foldhem).
[[nodiscard]] std::expected<DynamoIntegralFields, std::string>
DynamoFieldlineIntegrals(const DynamoIntegralInput& in,
                         DynamoIntegralFields* before_fold = nullptr);

// Per-magnetic-latitude fieldline accumulation segment: writes only rows jb..je
// (inclusive) of the 7 2D arrays (zigm11/zigm22/zigmc/zigm2/zigm1/rim1/rim2),
// leaving all other cells untouched as provided by the caller. Bands are
// independent, so when np>1 each rank accumulates only its own magnetic
// latitude band and gathers the raw results via a single Allgatherv (~63 KB per
// array). **Excludes** the partitioning of complete_integrals' magnetic
// latitude band: `size` ranks split `nmlat` rows, each taking [j_first, j_last]
// (inclusive). Both places must use the exact same partitioning --
// PrepareDynamoInputs uses it to decide which rank receives each band's
// regridded fields, and DynamoFieldlineIntegrals uses it to decide which rows
// to accumulate. Full domain when size<=1.
struct DynamoMagBand {
  int j_first = 1;
  int j_last = 0;  // 0 means up to nmlat (full domain)
};

[[nodiscard]] inline DynamoMagBand DynamoMagBandFor(const int size,
                                                    const int rank,
                                                    const int nmlat) {
  DynamoMagBand b;
  if (size <= 1) {
    b.j_first = 1;
    b.j_last = nmlat;
    return b;
  }
  const int chunk = (nmlat + size - 1) / size;
  b.j_first = 1 + rank * chunk;
  b.j_last = std::min(nmlat, b.j_first + chunk - 1);
  if (b.j_first > nmlat) {
    b.j_first = 1;
    b.j_last = 0;
  }
  return b;
}

// Equator/pole folding -- that stage needs full-domain rows, so each rank runs
// it locally after gathering.
void DynamoFieldlineRawBand(const DynamoIntegralInput& in, int jb, int je,
                            DynamoIntegralFields* out);

// rhspde (pdynamo.F:1672-1819): compute PDE right-hand side rhs from rim1/rim2
// and cached boundary samples.
struct DynamoRhsInput {
  int nmlat = 0, nmlon = 0;
  double r0 = 0.0;  // R_E + h0 (km); rhs is multiplied by r0*1e3 at the end (km -> m)
  std::vector<double> rim1, rim2;      // (nmlonp1 x nmlat) final values after folding
  std::vector<double> feq_jpm1;        // nmlonp1*2*7
  std::vector<double> fpole_jpm2;      // nmlonp1*4*7
  std::vector<double> rcos0s, dt1dts;  // nmlat (consdyn)
};

// Returns rhs_nhem: (nmlonp1 x nmlat) row-major, populated in the northern
// hemisphere (j>=jlateq) and 0 in the southern hemisphere (matching pdynamo
// rhspde's nhem indexing convention). Returns error string on failure.
[[nodiscard]] std::expected<std::vector<double>, std::string> DynamoRhs(
    const DynamoRhsInput& in);

// rhs transfer from gather_pdyn (pdynamo.F:1863-1885): reorder nhem-indexed
// rhs_nhem into SH-indexed rhs_glb (assembled grid order: row 1 = magnetic
// equator ... row nmlat0 = north pole, remainder 0). This is the exact rhs_glb
// layout read by 8i-1 AssembleDynamoCoefficients.
[[nodiscard]] std::vector<double> RhsNhemToGlb(
    const std::vector<double>& rhs_nhem, int nmlat, int nmlon);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNAMO_INTEGRALS_H_
