#include "mag_grid.h"

#include <cmath>
#include <vector>

namespace tiegcm {
namespace {

// consdyn constants from cons.F. pi_dyn uses the literal from cons.F.
constexpr double kPiDyn = 3.14159265358979312;
constexpr double kRe = 6.37122e8;  // cm, Earth radius
constexpr double kH0 = 9.0e6;      // cm
constexpr double kR0 = kRe + kH0;  // 6.46122e8 cm
constexpr double kR1 = 1.06e7;     // cm
constexpr double kAlfa = 1.668;

}  // namespace

MagneticGrid MagneticGrid::FromGrid(const Grid& grid) {
  MagneticGrid m;
  m.nmlat = grid.Nmlat();
  m.nmlon = grid.Nmlon();
  const int nmlonp1 = m.nmlon + 1;
  m.ylatm.resize(m.nmlat);
  m.ylonm.resize(nmlonp1);
  m.rcos0s.resize(m.nmlat);

  const double dlatm = kPiDyn / (m.nmlat - 1.0);
  const double dlonm = 2.0 * kPiDyn / m.nmlon;

  // theta0(j) uniform, j 0-based (1-based in Fortran).
  std::vector<double> theta0(m.nmlat);
  for (int j = 0; j < m.nmlat; ++j) {
    theta0[j] = -kPiDyn / 2.0 + j * dlatm;
  }

  // At the poles, use theta0 directly and rcos0s=1.
  m.ylatm[0] = theta0[0];
  m.ylatm[m.nmlat - 1] = theta0[m.nmlat - 1];
  m.rcos0s[0] = 1.0;
  m.rcos0s[m.nmlat - 1] = 1.0;
  for (int j = 1; j <= m.nmlat - 2; ++j) {
    const double tanth0 = std::fabs(std::tan(theta0[j]));
    const double t0sq = tanth0 * tanth0;
    const double denom = std::pow(1.0 + t0sq, kAlfa);
    const double hamh0 =
        kR1 * tanth0 + kR0 * std::pow(tanth0, 2.0 + 2.0 * kAlfa) / denom;
    const double tanths = std::sqrt(hamh0 / kR0);
    const double thsq = tanths * tanths;
    const double mag = std::atan(tanths);         // >= 0
    m.ylatm[j] = (theta0[j] < 0.0) ? -mag : mag;  // sign(atan(tanths), theta0)
    m.rcos0s[j] = std::sqrt((1.0 + thsq) / (1.0 + t0sq));
  }

  for (int i = 0; i < nmlonp1; ++i) {
    m.ylonm[i] = -kPiDyn + i * dlonm;
  }

  // table(:,2) from consdyn (cons.F:488-515). consdyn uses pi=4*atan(1) (same
  // double as kPiDyn). table(i,1)=(i-1)*dtheta; table(i,2) is solved by 7
  // Newton iterations using verbatim Fortran expressions
  // (t=tan(x), g=sqrt(r1/r0*t+t^(2+2alfa)/(1+t^2)^alfa),
  // T=tan((i-1)dtheta), x<-x-(g-T)*2g/D). 91 entries, indices 0..90 <-> Fortran 1..91.
  const double kPi = 4.0 * std::atan(1.0);
  const double dtheta = kPi / (2.0 * 90.0);
  m.table2.assign(91, 0.0);
  std::vector<double> t1(91, 0.0);    // table(:,1)
  std::vector<double> tanT(91, 0.0);  // table2(:,4)=tan(table(i,1))
  t1[0] = 0.0;
  m.table2[0] = 0.0;
  for (int i = 1; i <= 90; ++i) t1[i] = t1[i - 1] + dtheta;  // i=2..91
  for (int i = 1; i <= 89; ++i) {                            // Fortran i=2..90
    tanT[i] = std::tan(t1[i]);
    m.table2[i] = t1[i];
  }
  m.table2[90] = t1[90];  // table(91,2)=table(91,1)=π/2
  for (int n = 0; n < 7; ++n) {
    for (int i = 1; i <= 89; ++i) {  // Fortran i=2..90
      const double x = m.table2[i];  // table2(:,3)
      const double t = std::tan(x);  // table(i,2)=tan(x)
      const double t2 = t * t;
      const double g = std::sqrt(kR1 / kR0 * t +
                                 std::pow(t, 2.0 * (1.0 + kAlfa)) /
                                     std::pow(1.0 + t2, kAlfa));  // table2(:,5)
      const double D = kR1 / kR0 * (1.0 + t2) +
                       2.0 * std::pow(t, 2.0 * kAlfa + 1.0) *
                           (1.0 + kAlfa + t2) / std::pow(1.0 + t2, kAlfa);
      m.table2[i] = x - (g - tanT[i]) * 2.0 * g / D;
    }
  }
  return m;
}

MagneticHistoryAxes MagneticHistoryAxes::FromGrid(const Grid& grid) {
  const MagneticGrid mag = MagneticGrid::FromGrid(grid);
  constexpr double kRtd = 180.0 / kPiDyn;
  MagneticHistoryAxes axes;
  axes.mlon.resize(mag.ylonm.size());
  axes.mlat.resize(mag.ylatm.size());
  for (size_t i = 0; i < mag.ylonm.size(); ++i) {
    axes.mlon[i] = mag.ylonm[i] * kRtd;
  }
  for (size_t j = 0; j < mag.ylatm.size(); ++j) {
    axes.mlat[j] = mag.ylatm[j] * kRtd;
  }
  const int n = grid.Nmlevp1();
  const double dlev = grid.Zpmid(2) - grid.Zpmid(1);
  axes.mlev.resize(static_cast<size_t>(n));
  axes.imlev.resize(static_cast<size_t>(n));
  for (int k = 0; k < n; ++k) {
    axes.mlev[static_cast<size_t>(k)] = -8.25 + k * dlev;
    axes.imlev[static_cast<size_t>(k)] = -8.5 + k * dlev;
  }
  return axes;
}

}  // namespace tiegcm
