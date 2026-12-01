#ifndef TIEGCM_ELECTRODYNAMICS_APEX_MATH_H_
#define TIEGCM_ELECTRODYNAMICS_APEX_MATH_H_

#include <array>
#include <cmath>
#include <expected>
#include <string>

#include "apex.h"
#include "igrf.h"

namespace tiegcm {

// Three small kernels in apex.F90 actually used by the production path
// (Apex-A): subsol, solgmlon, dypol. Does not touch the IGRF table (C++
// IgrfTable::Sample/ApexCoefficients is already a bit-exact match for cofrm;
// callers fetch gb/gv by date and pass them in). Return types reuse the public
// structs in apex.h, and the Apex-C C++ backend shares the same signatures.
// dypol: compute the dipole axis from gb(2), gb(3), gb(4) (C++ array indices
// 1, 2, 3; 0 is a placeholder). re uses module constant 6371.2 km, and rtd
// uses 45/atan(1) (matching module assignments verbatim).
[[nodiscard]] DipolePole DipolePoleFromGb(double g2, double g3, double g4);

// Degrees <-> radians: rtd = 45/atan(1) (module assignment), dtr = 1/rtd.
[[nodiscard]] inline double ApexRadiansToDegrees() {
  return 45.0 / std::atan(1.0);
}
[[nodiscard]] inline double ApexDegreesToRadians() {
  return 1.0 / ApexRadiansToDegrees();
}

// Dipole geometry read by dipapx/fndapx (derived from dypol output in apex_sub, not directly from cofrm).
struct ApexDipoleGeometry {
  double colat_deg = 0.0;  // Geomagnetic dipole colatitude (deg)
  double elon_deg = 0.0;   // Geomagnetic dipole east longitude (deg)
  double ctp = 0.0;        // cos(colatitude)
  double stp = 0.0;        // sin(colatitude)
};

// apex_sub: ctp=cos(clat*dtr), stp=sqrt(1-ctp^2). Inputs use DipolePole's
// colat/elon (dypol output); do not use intermediate values from cofrm directly.
[[nodiscard]] ApexDipoleGeometry MakeDipoleGeometry(const DipolePole& pole);

// convrt/gd2cart (Apex-B): geodetic <-> geocentric coordinates. req uses module
// constant 6378.16 km (note: not re=6371.2; dipapx uses req for a).
// Ports only iflag=1/2/3 used by call sites (iflag=4 has no callers; see header comment).
struct CylindricalPoint {
  double rho_km = 0.0;  // Distance from Earth's spin axis
  double z_km = 0.0;    // Height above equatorial plane
};
[[nodiscard]] CylindricalPoint GeodeticToCylindrical(double gdlat_deg,
                                                     double alt_km);
struct GeocentricPoint {
  double glat_deg = 0.0;  // Geocentric latitude (deg)
  double r_km = 0.0;      // Geocentric radius
};
[[nodiscard]] GeocentricPoint GeodeticToGeocentric(double gdlat_deg,
                                                   double alt_km);
struct GeodeticPoint {
  double gdlat_deg = 0.0;
  double alt_km = 0.0;
};
// convrt(iflag=3): cylindrical -> geodetic (iterative series, verbatim port).
[[nodiscard]] GeodeticPoint CylindricalToGeodetic(double rho_km, double z_km);
inline void GeoToCartesian(double gdlat_deg, double glon_deg, double alt_km,
                           double* x_km, double* y_km, double* z_km) {
  const CylindricalPoint cyl = GeodeticToCylindrical(gdlat_deg, alt_km);
  const double ang = glon_deg * ApexDegreesToRadians();
  *x_km = cyl.rho_km * std::cos(ang);
  *y_km = cyl.rho_km * std::sin(ang);
  *z_km = cyl.z_km;
}

// feldg(iflag=1): IGRF field (north/east/down, gauss) and |B| at geographic point (gdlat, glon, alt).
// feldg(iflag=2): field (x/y/z components, gauss) and |B| in geocentric Cartesian coords (units of Re).
// feldg(iflag=3): same position as 2, replacing gb with gv (potential coefficients) and babs with
//   potential (b·x)*re*0.1. g/gv are module gb/gv (including placeholder index 0, kApexCoefSize elements total).
struct GeoField {
  double north = 0.0;
  double east = 0.0;
  double down = 0.0;
  double magnitude = 0.0;
};
struct CartField {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double magnitude = 0.0;
};
[[nodiscard]] GeoField IgrfGeodetic(
    double gdlat_deg, double glon_deg, double alt_km,
    const std::array<double, kApexCoefSize>& gb);
[[nodiscard]] CartField IgrfCartesian(
    double x_re, double y_re, double z_re,
    const std::array<double, kApexCoefSize>& gb);
[[nodiscard]] double IgrfPotential(double x_re, double y_re, double z_re,
                                   const std::array<double, kApexCoefSize>& gv);

// dipapx: approximate apex radius and longitude from local field. When bhor==0, returns alon=0, a=1e34 per original.
struct DipoleApexApprox {
  double a = 0.0;     // apex radius, 1 + h_A/R_eq
  double alon = 0.0;  // apex longitude (deg)
};
[[nodiscard]] DipoleApexApprox DipoleApex(double gdlat_deg, double gdlon_deg,
                                          double alt_km, double bnorth,
                                          double beast, double bdown,
                                          const ApexDipoleGeometry& dipole);

// fint: quadratic interpolation through three points.
[[nodiscard]] inline double QuadInterp(double a1, double a2, double a3,
                                       double a4, double a5, double a6,
                                       double a7) {
  return ((a2 - a3) * (a7 - a2) * (a7 - a3) * a4 -
          (a1 - a3) * (a7 - a1) * (a7 - a3) * a5 +
          (a1 - a2) * (a7 - a1) * (a7 - a2) * a6) /
         ((a1 - a2) * (a1 - a3) * (a2 - a3));
}

// Adams tracing state for itrace (absorbs module y/yp/yapx/nstp/ds/sgn/bx,by,bz,bb
// without COMMON). Units match linapx: y in km, ds is step size in km.
struct TracerState {
  double y[3] = {0.0, 0.0, 0.0};   // Current point (geocentric Cartesian, km)
  double yp[3] = {0.0, 0.0, 0.0};  // Previous point (km)
  double yapx[3][3] = {};          // Last three points (yapx[i][j]: component i, step j)
  double bx = 0.0, by = 0.0, bz = 0.0;  // Field direction at current point (gauss, norm bb)
  double bb = 0.0;                      // |B|
  double sgn = 1.0;                     // Tracing direction
  double ds = 0.0;                      // Step size (km)
  int nstp = 0;                         // Completed step count (caller increments +1 before each step)
  // Internal SAVE state of itrace: Adams coefficient denominators and yploc history (computed from ds on first step).
  double d2 = 0.0, d6 = 0.0, d12 = 0.0, d24 = 0.0;
  double yploc[3][4] = {};
};

// Single step of itrace: iapx=1 to continue, =2 when apex was just crossed.
// yapx/yp/nstp/ds/sgn/bx,by,bz,bb are all explicit state; caller (linapx equivalent)
// populates field before each step and increments nstp++ afterward.
[[nodiscard]] int ItraceStep(TracerState* state);

// fndapx: after crossing the apex, interpolate the last three steps to find apex height and coordinates.
// yapx holds the last three traced steps (column-major yapx(i,j)); alt/zmag are the starting altitude
// and z-component (zmag sets the sign of alat). Rejects if a<1 (Fortran calls STOP).
struct ApexCrossing {
  double a = 0.0;     // (req + apex altitude) / req
  double alat = 0.0;  // apex latitude (deg, with starting hemisphere sign)
  double alon = 0.0;  // apex longitude (deg)
};
[[nodiscard]] std::expected<ApexCrossing, std::string> FindApex(
    const double yapx[3][3], double alt_km, double zmag,
    const std::array<double, kApexCoefSize>& gb,
    const ApexDipoleGeometry& dipole);

struct SubsolarPoint {
  double lat_deg = 0.0;  // Subsolar geographic latitude (deg)
  double lon_deg = 0.0;  // Subsolar geographic longitude (deg, -180..180)
};

// subsol: date/time -> subsolar point. Rejects years outside [1601,2100]
// (Fortran calls STOP; returns expected here).
[[nodiscard]] std::expected<SubsolarPoint, std::string> SubsolarPointAt(
    int year, int day_of_year, int hour, int minute, double second);

// solgmlon: geographic (xlat, xlon) and dipole pole (colat, elon) -> geomagnetic dipole longitude (deg).
// Returns atan2 in [-180,180] as-is without extra wrapping.
[[nodiscard]] double SoloGmlon(double xlat_deg, double xlon_deg,
                               double colat_deg, double elon_deg);

// trilin: trilinear interpolation and partial derivatives in all three directions (term-by-term match with Fortran).
// u is passed as a Fortran column-major 2x2x2 block: u[(i-1) + 2*(j-1) + 4*(k-1)].
struct TrilinResult {
  double fu = 0.0;
  double dfudx = 0.0;  // wrt i (x direction)
  double dfudy = 0.0;  // wrt j (y direction)
  double dfudz = 0.0;  // wrt k (z direction)
};
[[nodiscard]] TrilinResult Trilinear(const double u[8], double xi, double yj,
                                     double zk);

// intrp: trilinearly interpolate (glat, glon, alt) in the apex grid table and scale
// dfxdth=-dfxdn*rtd/dlat etc. into derivatives wrt deg/km. Returns an error if no
// bracketing box is found (Fortran writes to stdout and sets ier=1; uses expected here).
struct InterpResult {
  double fx = 0.0, fy = 0.0, fz = 0.0, fv = 0.0;
  double dfxdth = 0.0, dfydth = 0.0, dfzdth = 0.0, dfvdth = 0.0;
  double dfxdln = 0.0, dfydln = 0.0, dfzdln = 0.0, dfvdln = 0.0;
  double dfxdh = 0.0, dfydh = 0.0, dfzdh = 0.0, dfvdh = 0.0;
};
[[nodiscard]] std::expected<InterpResult, std::string> InterpField(
    const std::vector<double>& x, const std::vector<double>& y,
    const std::vector<double>& z, const std::vector<double>& v, int nlat,
    int nlon, int nalt, const std::vector<double>& gplat,
    const std::vector<double>& gplon, const std::vector<double>& gpalt,
    double glat_deg, double glon_deg, double alt_km);

// adpl: add back the pseudo-dipole components to x,y,z,v and their partial derivatives (called after intrp, verbatim match).
struct ApexField {
  double fx = 0.0, fy = 0.0, fz = 0.0, fv = 0.0;
  double dfxdth = 0.0, dfydth = 0.0, dfzdth = 0.0, dfvdth = 0.0;
  double dfxdln = 0.0, dfydln = 0.0, dfzdln = 0.0, dfvdln = 0.0;
};
[[nodiscard]] ApexField AddDipole(ApexField field, double glat_deg,
                                  double glon_deg,
                                  const ApexDipoleGeometry& dipole);

// Single-point trace from linapx (the segment of apex_sub excluding cofrm/dypol/vmp):
// starting at (gdlat, glon, alt), outputs apex altitude/latitude/longitude and starting field
// (gauss, matching linapx; conversion to nT (*1e5) belongs to apex_sub; mka ignores field magnitude and only uses the sign of zdown).
struct TracedPoint {
  double aht = 0.0;
  double alat = 0.0;
  double alon = 0.0;
  double xmag = 0.0;  // Northward, gauss
  double ymag = 0.0;  // Eastward, gauss
  double zmag = 0.0;  // Downward, gauss
  double fmag = 0.0;  // |B|, gauss
};
[[nodiscard]] std::expected<TracedPoint, std::string> TraceFieldLine(
    double gdlat_deg, double gdlon_deg, double alt_km,
    const std::array<double, kApexCoefSize>& gb,
    const ApexDipoleGeometry& dipole);

// apex_mka: trace every point on the geographic grid and assemble the four tables x/y/z/v (C order [lat][lon][alt]).
// Caller handles cofrm/dypol (gb/gv and dipole are ready), so they are not called here.
// kpol polar rows copy the lon=0 column directly; glatmx/glatmn follow the original values.
struct ApexTables {
  int nlat = 0, nlon = 0, nalt = 0;
  std::vector<double> glat, glon, galt;
  std::vector<double> x, y, z, v;
  double glatmx = 0.0, glatmn = 0.0;
};
[[nodiscard]] std::expected<ApexTables, std::string> BuildApexTables(
    const std::array<double, kApexCoefSize>& gb,
    const std::array<double, kApexCoefSize>& gv,
    const ApexDipoleGeometry& dipole, double vp,
    const std::vector<double>& gplat, const std::vector<double>& gplon,
    const std::vector<double>& gpalt);

// ---- Apex-D: apex_mall assembly chain ----

// Geodetic gradients of x,y,z,v after intrp/adpl (east/north/up, 1/km).
// Index 0=east, matching Fortran (1,2,3)=(east,north,up).
struct FieldGrads {
  std::array<double, 3> x{}, y{}, z{}, v{};
};

// gradxyzv: geodetic east/north/up gradients. cth=sin(glat*dtr), sth=cos(glat*dtr)
// (naming quirk from adpl, copied verbatim). dh comes directly from intrp (bypasses adpl) and is passed separately.
// Constants 40680925/272340/40408585 use the original literal values (rounded req**2 and req**2*E2);
// do not recompute from req.
[[nodiscard]] FieldGrads GradXyzV(double alt_km, double cth, double sth,
                                  const ApexField& field, double dfxdh,
                                  double dfydh, double dfzdh, double dfvdh);

// grapxyzv: recomputed eastward gradients near the poles (updates only [0] component). Returns eastward values of x,y,z,v.
[[nodiscard]] std::array<double, 4> GradEastNearPole(double alt_km, double cth,
                                                     double sth, double dfxdln,
                                                     double dfydln,
                                                     double dfzdln,
                                                     double dfvdln);

// gradlpv: compute field and apex lat/lon gradients from x,y,z,v and their gradients.
// vp is the dipole potential amplitude (T.m), bo=vp*1e6. Fortran calls STOP if clm>1; returns expected here.
// b is in nT; angles are output in degrees.
struct GradLpvResult {
  double xlatm_deg = 0.0;
  double alon_deg = 0.0;
  double vmp = 0.0;  // T.m
  double qdlat_deg = 0.0;
  double clm = 0.0;
  double r3_2 = 0.0;
  std::array<double, 3> grclm{}, clmgrp{}, rgrlp{}, b{};
};
[[nodiscard]] std::expected<GradLpvResult, std::string> GradLpv(
    double hr_km, double alt_km, double fx, double fy, double fz, double fv,
    const FieldGrads& grads, double vp);

// basevec: Richmond base vectors. Inputs and outputs match the original verbatim (b is also east,north,up).
struct BaseVecResult {
  double bmag = 0.0;  // nT
  double sim = 0.0;
  double si = 0.0;
  double f = 0.0;
  double d = 0.0;
  double w = 0.0;
  std::array<double, 3> bhat{}, d1{}, d2{}, d3{}, e1{}, e2{}, e3{};
  std::array<double, 2> f1{}, f2{};
};
[[nodiscard]] BaseVecResult BaseVec(double hr_km, double xlatm_deg,
                                    const std::array<double, 3>& grclm,
                                    const std::array<double, 3>& clmgrp,
                                    const std::array<double, 3>& rgrlp,
                                    const std::array<double, 3>& b_nt,
                                    double clm, double r3_2);

// Fill value for setmiss (module parameter xmiss).
constexpr double kApexMissing = -32767.0;

// gm2gc: centered-dipole initial guess (quasi-dipole -> geocentric). Note that the
// original uses gmlon without elon (adding elon back only at the end) and wraps
// only gclon<-180—copied verbatim.
struct GeocentricGuess {
  double glat_deg = 0.0;
  double glon_deg = 0.0;
};
[[nodiscard]] GeocentricGuess DipoleToGeoGuess(
    double qdlat_deg, double qdlon_deg, const ApexDipoleGeometry& dipole);

// apex_q2g: quasi-dipole inverse transform (functional inverse of apex_mall). 20 Newton iterations
// with convergence criterion dist2<=precise (7.6e-11); Fortran calls STOP if intrp finds no bracketing box,
// whereas this returns expected; failing to converge in 20 steps returns {0,0,ier=1} (Fortran keeps initial
// gdlat/gdlon=0 instead of returning the last iterate).
// Exact hits at qdlat==±90 are nudged away by sqrt(precise)*rtd per original.
[[nodiscard]] std::expected<GeoPoint, std::string> QuasiDipoleToGeo(
    const ApexTables& tables, const ApexDipoleGeometry& dipole,
    double qdlat_deg, double qdlon_deg, double alt_km);

struct ApexMallResult {
  ApexPoint point;  // Filled with kApexMissing (setmiss) if intrp finds no bracketing box, ier=1
  int ier = 0;
};

// apex_mall: full single-point modified-apex calculation. `tables` is the output
// of BuildApexTables (or equivalent); dipole/vp are provided by the caller. Polar
// regions (|glat| beyond glatmx/mn) take the glatx branch to recompute eastward
// gradients, matching the original.
[[nodiscard]] std::expected<ApexMallResult, std::string> ApexMall(
    const ApexTables& tables, const ApexDipoleGeometry& dipole, double vp,
    double glat_deg, double glon_deg, double alt_km, double hr_km);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_APEX_MATH_H_
