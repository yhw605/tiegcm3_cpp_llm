#ifndef TIEGCM_ELECTRODYNAMICS_MAGFIELD_H_
#define TIEGCM_ELECTRODYNAMICS_MAGFIELD_H_

#include <cstddef>
#include <vector>

#include "mag_geometry.h"

namespace tiegcm {

// Quantities derived by magdyn (magfield.F) from apxparm magnetic field
// components on the geographic interior grid i=1..nlon, j=1..nlat. Units:
// angles in radians; bx/by/bz are unit vector components; bmod2 is magnetic
// field strength (Gauss). Direct inputs to lamdas/ionvel.
struct MagFieldDerived {
  int nlon = 0, nlat = 0;
  std::vector<double> rlatm, rlonm;                       // magnetic lat/lon (radians)
  std::vector<double> dipmag, decmag;                     // dip angle / declination (radians)
  std::vector<double> sndec, csdec, sn2dec, sncsdc;       // trig quantities of declination
  std::vector<double> bx, by, bz, bmod2;                  // unit magnetic components and strength

  [[nodiscard]] std::size_t Idx(int i, int j) const {
    return static_cast<std::size_t>(j - 1) * nlon + (i - 1);
  }
};

// Minimum dip angle threshold dipmin = sin(2*dlat*dtr), with dlat = 180/nlat deg.
// Literal formula from cons.F (uses the sine value as a radian threshold, matching Fortran).
[[nodiscard]] double DipminFromNlat(int nlat);

// Model longitude 1..nlonp4 -> MagFieldDerived interior column 1..nlon. magdyn
// stores interior column i at model longitude i+2 (magfield.F:122-131), and
// fills the two periodic points at each end as copies of the last/first two
// interior columns per magfield.F:160-178. Electrodynamics routines such as
// lamdas/oplus index magnetic quantities by model longitude, so they read the
// column after this mapping.
[[nodiscard]] int InteriorLon(int model_lon, int nlon);

// Derive magdyn quantities from MagneticGeometry (interior grid; convert model
// longitudes and periodic points using InteriorLon above).
[[nodiscard]] MagFieldDerived DeriveMagField(const MagneticGeometry& geom);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_MAGFIELD_H_
