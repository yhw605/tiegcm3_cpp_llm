#ifndef TIEGCM_FORCING_GEOPACK_H_
#define TIEGCM_FORCING_GEOPACK_H_

#include <expected>
#include <string>

namespace tiegcm {

// Subset of geopack.F's recalc/geogsw_08/smgsw_08 and dates.F's mjd2ut actually used by
// GAMERA oneway (three bind calls in mage_oneway.cc). State is explicitly held in GeopackState,
// avoiding Fortran COMMON blocks.
//
// Only the coordinate-rotation parts are ported: IGRF coefficients take only the three dipole terms
// (G_10/G_11/H_11, whose Schmidt normalization is identically 1, see geopack.F:300); E matrix,
// CFI/SFI, PSI, and the IGRF field itself (IGRF_GEO_08 family) are neither read nor written —
// oneway's two rotations (GEO->GSW, GSW->SM) use only the A matrix and SPS/CPS.
struct GeopackState {
  double a11 = 0.0;
  double a21 = 0.0;
  double a31 = 0.0;
  double a12 = 0.0;
  double a22 = 0.0;
  double a32 = 0.0;
  double a13 = 0.0;
  double a23 = 0.0;
  double a33 = 0.0;
  double sps = 0.0;
  double cps = 0.0;
};

// recalc(year, iday, ihour, minute, second). VGSE is fixed at (-400,0,0), i.e., standard GSM
// (comment at geopack.F:536-538). Year is clamped to [1965,2025], matching RECALC_08's IY clamping
// (the WRITE warning there is not ported: it is only a log message).
[[nodiscard]] std::expected<void, std::string> RecalcGeopack(
    int year, int iday, int ihour, int minute, int second, GeopackState* state);

// tiegcm_geo_to_sm: first geogsw_08(J=+1) GEO->GSW, then smgsw_08(J=-1) GSW->SM.
// Inputs and outputs are geocentric Cartesian coordinates (arbitrary units; both steps are pure rotations).
inline void GeoToSm(const GeopackState& state, double xgeo, double ygeo,
                    double zgeo, double* xsm, double* ysm, double* zsm) {
  const double xgsw = state.a11 * xgeo + state.a12 * ygeo + state.a13 * zgeo;
  const double ygsw = state.a21 * xgeo + state.a22 * ygeo + state.a23 * zgeo;
  const double zgsw = state.a31 * xgeo + state.a32 * ygeo + state.a33 * zgeo;
  *xsm = xgsw * state.cps - zgsw * state.sps;
  *ysm = ygsw;
  *zsm = xgsw * state.sps + zgsw * state.cps;
}

// dates.F's mjd2ut: MJD -> year/doy/month/day/hour/minute/second. id is fixed to the
// julian(11) -> date_doy(1) -> hms_sod(1) branch; other branches (ut2mjd, forward id=0)
// are unused by oneway and not ported. Invalid day-of-year is rejected just like date_doy
// (Fortran uses STOP; C++ uses expected).
struct UtBreakdown {
  int year = 0;
  int doy = 0;
  int month = 0;
  int day = 0;
  int hour = 0;
  int minute = 0;
  double second = 0.0;
};

[[nodiscard]] std::expected<UtBreakdown, std::string> MjdToUt(double mjd);

}  // namespace tiegcm

#endif  // TIEGCM_FORCING_GEOPACK_H_
