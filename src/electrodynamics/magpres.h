#ifndef TIEGCM_ELECTRODYNAMICS_MAGPRES_H_
#define TIEGCM_ELECTRODYNAMICS_MAGPRES_H_

#include <cstddef>
#include <vector>

namespace tiegcm {

// magpres_grav from magpres_g.F. Computes pressure-gradient and gravity
// currents je1oD and je2oD (A/cm^2) on the geographic grid for pdynamo to add
// to the dynamo RHS.
//
// Fortran only calls this when idynamo>0 and current_pg>0 (advance.F:609-633).
// This holds that formula and is kept out of AdvanceDynamics because there is
// no consumer when DYNAMO=0.
//
// Indices are 1-based, matching Fortran. Plasma fields include longitude halos
// i=1..nlon+4 and latitude halos j=0..nlat+1 (horizontal differences read i+-1,
// j+-1). Magnetic geometry is on geographic points: i=1..nlon+1, j=0..nlat+1.
// Magnetic field uses bmod(i-2) (same offset as ionvel); dvec/D use model
// longitude directly, wrapping to i-nlon when i>nlon+1. These two indexings
// differ by 2, following magpres_g.F:117-242.
struct MagpresInput {
  int nlon = 0;
  int nlat = 0;
  int nlevp1 = 0;

  // Window actually stored for plasma fields (defaults to full grid). The
  // horizontal-difference stencil only needs i+-1, lat+-1, k+-1, so subdomain
  // callers only need "compute block + 1-cell halo": full-grid shape under np16
  // would zero-initialize 45 MB per call, an order of magnitude costlier than
  // the kernel itself. Geometry fields ignore this window -- they are indexed
  // absolutely via Geo/Dvec/Interior and remain full-domain.
  int i_lo = 1;
  int j_lo = 0;
  int iw = 0;  // 0 means use Nlonp4()

  // (k,i,j), k fastest. j is 0-based.
  std::vector<double> z, te, ti, ne, op, o2p, nplus, n2p, nop;
  // Geographic points, j is 0-based, i=1..nlonp1.
  std::vector<double> xb, yb, zb, bmod, alatm;
  // (i,j,3,2), j=1..nlat. Component order matches MagneticGeometry::DvecIdx.
  std::vector<double> dvec, dddarr;

  [[nodiscard]] int Nlonp1() const { return nlon + 1; }
  [[nodiscard]] int Nlonp4() const { return nlon + 4; }
  [[nodiscard]] int Width() const { return iw > 0 ? iw : Nlonp4(); }

  [[nodiscard]] std::size_t Plasma(int k, int i, int j) const {
    return (static_cast<std::size_t>(j - j_lo) * Width() + (i - i_lo)) *
               nlevp1 +
           (k - 1);
  }
  [[nodiscard]] std::size_t Geo(int i, int j) const {
    return static_cast<std::size_t>(j) * Nlonp1() + (i - 1);
  }
  [[nodiscard]] std::size_t Dvec(int i, int j, int comp, int which) const {
    return (static_cast<std::size_t>(j - 1) * Nlonp1() + (i - 1)) * 6 +
           (which - 1) * 3 + (comp - 1);
  }
  [[nodiscard]] std::size_t Interior(int i, int j) const {
    return static_cast<std::size_t>(j - 1) * Nlonp1() + (i - 1);
  }
};

struct MagpresOutput {
  int nlon = 0;
  int nlat = 0;
  int nlevp1 = 0;
  // Same convention as MagpresInput: stores only the written window, defaulting
  // to the full grid. FillMagpresPeriodicColumns expects full-grid shape, so
  // do not call it on windowed outputs.
  int i_lo = 1;
  int j_lo = 1;
  int iw = 0;               // 0 means use nlon+4
  std::vector<double> je1;  // (k,i,j), k fastest
  std::vector<double> je2;

  [[nodiscard]] int Width() const { return iw > 0 ? iw : nlon + 4; }

  [[nodiscard]] std::size_t At(int k, int i, int j) const {
    return (static_cast<std::size_t>(j - j_lo) * Width() + (i - i_lo)) *
               nlevp1 +
           (k - 1);
  }
};

// Serial full-domain version. Periodic columns are copied in place per the
// np=1 branch of mp_periodic_f3d. Returns all zeros if dimensions are insufficient.
[[nodiscard]] MagpresOutput MagneticPressureGravity(const MagpresInput& in);

// Compute only i_begin..i_end x lat_begin..lat_end (inclusive, must lie within
// physical columns 3..nlon+2 and 1..nlat), writing into caller-allocated
// full-grid out. This matches Fortran magpres_grav on subdomains: every cell
// evaluates the exact same expressions. Periodic columns are not filled here;
// call FillMagpresPeriodicColumns after gathering onto the full grid.
void MagneticPressureGravityBlock(const MagpresInput& in, int i_begin,
                                  int i_end, int lat_begin, int lat_end,
                                  MagpresOutput* out);

// np=1 branch of mp_periodic_f3d: copy interior columns into the four periodic columns.
void FillMagpresPeriodicColumns(MagpresOutput* out);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_MAGPRES_H_
