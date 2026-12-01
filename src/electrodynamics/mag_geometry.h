#ifndef TIEGCM_ELECTRODYNAMICS_MAG_GEOMETRY_H_
#define TIEGCM_ELECTRODYNAMICS_MAG_GEOMETRY_H_

#include <cstddef>
#include <expected>
#include <string>
#include <vector>

#include "apex.h"
#include "grid.h"
#include "mag_grid.h"

namespace tiegcm {

// Full dynamo magnetic geometry, corresponding to the magfield_module arrays
// assembled by getapex.F/apxparm plus cons.F/consdyn. Direct input to pdynamo.
//
// Three index sets, all 1-based (except ylatg, which includes j=0):
//   Geographic with halo  i=1..nlonp1, j=0..nlatp1  -> Geo(i,j)
//   Geographic interior   i=1..nlonp1, j=1..nlat    -> Interior(i,j)
//   Magnetic grid         i=1..nmlonp1, j=1..nmlat  -> Mag(i,j)
// Multi-dimensional arrays (av/rjac/dvec/wt) place slow-varying (i,j) outer and (k,m)/(n) inner.
struct MagneticGeometry {
  int nlon = 0, nlonp1 = 0, nlat = 0, nlatp1 = 0;
  int nmlon = 0, nmlonp1 = 0, nmlat = 0;

  // Geographic coordinates (radians). ylatg is indexed directly by j=0..nlatp1 (including polar halo points);
  // ylong is indexed by i-1, i=1..nlonp1.
  std::vector<double> ylatg, ylong;

  // Geographic grid with halo (size (nlatp1+1)*nlonp1).
  std::vector<double> alatm, alonm;   // magnetic lat/lon (radians; alatm clamped at ylatm endpoints)
  std::vector<double> xb, yb, zb;     // geomagnetic north/east/down components (gauss)
  std::vector<double> bmod;           // geomagnetic field magnitude (gauss)
  std::vector<double> p;              // 1e5*|sim/si|/(bmag*d)
  std::vector<double> rjacd;          // det(rjac) = f
  std::vector<double> dim, djm;       // magnetic interpolation lon/lat fractions
  std::vector<int> im, jm;            // magnetic interpolation lon/lat base indices
  std::vector<double> av;             // (nlonp1,nlatp1+1,3,2) magnetic basis vectors a1,a2
  std::vector<double> rjac;           // (nlonp1,nlatp1+1,2,2) derivatives of magnetic coords wrt geographic

  // Geographic interior quantities (size nlat*nlonp1).
  std::vector<double> dvec;           // (nlonp1,nlat,3,2) d1,d2
  std::vector<double> dddarr, be3arr; // D and B_e3 scaled to 90 km
  std::vector<double> cslatm, snlatm; // cos/sin(alatm)
  std::vector<double> cslonm, snlonm; // cos/sin(alonm)

  // Geographic 1D trigonometric quantities.
  std::vector<double> cslatg, snlatg; // (0:nlatp1) cos/sin(ylatg)
  std::vector<double> cslong, snlong; // (nlonp1) cos/sin(ylong)

  // Magnetic grid -> geographic interpolation (size nmlat*nmlonp1; wt times 4).
  std::vector<double> gdlatdeg, gdlondeg;  // geographic lat/lon of each magnetic point (degrees)
  std::vector<int> ig, jg;                 // geographic interpolation base indices
  std::vector<double> wt;                  // (4,nmlonp1,nmlat) bilinear weights

  // consdyn: theta-coordinate derivatives (size nmlat).
  std::vector<double> dt0dts, dt1dts;

  [[nodiscard]] std::size_t Geo(int i, int j) const {
    return static_cast<std::size_t>(j) * nlonp1 + (i - 1);
  }
  [[nodiscard]] std::size_t Interior(int i, int j) const {
    return static_cast<std::size_t>(j - 1) * nlonp1 + (i - 1);
  }
  [[nodiscard]] std::size_t Mag(int i, int j) const {
    return static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
  }
  [[nodiscard]] std::size_t AvIdx(int i, int j, int k, int m) const {
    return Geo(i, j) * 6 + (m - 1) * 3 + (k - 1);
  }
  [[nodiscard]] std::size_t RjacIdx(int i, int j, int k, int m) const {
    return Geo(i, j) * 4 + (m - 1) * 2 + (k - 1);
  }
  [[nodiscard]] std::size_t DvecIdx(int i, int j, int k, int m) const {
    return Interior(i, j) * 6 + (m - 1) * 3 + (k - 1);
  }
  [[nodiscard]] std::size_t WtIdx(int n, int i, int j) const {
    return Mag(i, j) * 4 + (n - 1);
  }
};

// Assemble full magnetic geometry. date is fractional year (magnetic epoch); dynamo is the cons.F dynamo flag
// (<=0 dynamo off, dt1dts=0; >0 dynamo on). apex must be ready to call (Setup is called internally).
[[nodiscard]] std::expected<MagneticGeometry, std::string>
SetupMagneticGeometry(double date, const Grid& grid, const MagneticGrid& mgrid,
                      ApexBackend& apex, int dynamo);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_MAG_GEOMETRY_H_
