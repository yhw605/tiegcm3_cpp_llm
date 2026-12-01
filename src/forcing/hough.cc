#include "hough.h"

#include <cmath>

namespace tiegcm {

std::vector<double> HoughAlfk(int n, int m) {
  std::vector<double> cp(static_cast<std::size_t>(n / 2 + 1), 0.0);
  const int ma = m >= 0 ? m : -m;
  if (ma > n) return cp;
  if (n - 1 < 0) {
    cp[0] = std::sqrt(2.0);
    return cp;
  }
  if (n - 1 == 0) {
    if (ma != 0) {
      cp[0] = std::sqrt(0.75);
      if (m == -1) cp[0] = -cp[0];
    } else {
      cp[0] = std::sqrt(1.5);
    }
    return cp;
  }
  int nmms2 = 0;
  double fnum = 0.0, fnmh = 0.0, pm1 = 0.0;
  if ((n + ma) % 2 != 0) {
    nmms2 = (n - ma - 1) / 2;
    fnum = n + ma + 2;
    fnmh = n - ma + 2;
    pm1 = -1.0;
  } else {
    nmms2 = (n - ma) / 2;
    fnum = n + ma + 1;
    fnmh = n - ma + 1;
    pm1 = 1.0;
  }
  constexpr double kSc20 = 1024.0 * 1024.0;
  constexpr double kSc40 = kSc20 * kSc20;
  double t1 = 1.0 / kSc20;
  int nex = 20;
  double fden = 2.0;
  if (nmms2 >= 1) {
    for (int i = 1; i <= nmms2; ++i) {
      t1 = fnum * t1 / fden;
      if (t1 > kSc20) {
        t1 = t1 / kSc40;
        nex += 40;
      }
      fnum += 2.0;
      fden += 2.0;
    }
  }
  // Exact integer power of 2.
  t1 = t1 / std::pow(2.0, n - 1 - nex);
  if ((ma / 2) % 2 != 0) t1 = -t1;
  double t2 = 1.0;
  if (ma != 0) {
    for (int i = 1; i <= ma; ++i) {
      t2 = fnmh * t2 / (fnmh + pm1);
      fnmh += 2.0;
    }
  }
  const double cp2 = t1 * std::sqrt((n + 0.5) * t2);
  const double fnnp1 = n * (n + 1);
  const double fnmsq = fnnp1 - 2.0 * ma * ma;
  int l = (n + 1) / 2;
  if (n % 2 == 0 && ma % 2 == 0) l += 1;
  cp[static_cast<std::size_t>(l - 1)] = cp2;
  if (!(m >= 0)) {
    if (ma % 2 != 0)
      cp[static_cast<std::size_t>(l - 1)] =
          -cp[static_cast<std::size_t>(l - 1)];
  }
  if (l <= 1) return cp;
  double fk = n;
  double a1 = (fk - 2.0) * (fk - 1.0) - fnnp1;
  double b1 = 2.0 * (fk * fk - fnmsq);
  cp[static_cast<std::size_t>(l - 2)] =
      b1 * cp[static_cast<std::size_t>(l - 1)] / a1;
  while (true) {
    l -= 1;
    if (l <= 1) return cp;
    fk -= 2.0;
    a1 = (fk - 2.0) * (fk - 1.0) - fnnp1;
    b1 = -2.0 * (fk * fk - fnmsq);
    const double c1 = (fk + 1.0) * (fk + 2.0) - fnnp1;
    cp[static_cast<std::size_t>(l - 2)] =
        -(b1 * cp[static_cast<std::size_t>(l - 1)] +
          c1 * cp[static_cast<std::size_t>(l)]) /
        a1;
  }
}

double HoughLfpt(int n, int m, double theta, const std::vector<double>& cp) {
  const int ma = m >= 0 ? m : -m;
  if (ma > n) return 0.0;
  if (n > 0) {
    // 30
  } else {
    // n <= 0: 10
    if (ma > 0) {
      // 30
    } else {
      return std::sqrt(0.5);  // 20
    }
  }
  const int np1 = n + 1;
  (void)np1;
  const int nmod = n % 2;
  const int mmod = ma % 2;
  const double cdt = std::cos(theta + theta);
  const double sdt = std::sin(theta + theta);
  if (nmod <= 0) {
    if (mmod <= 0) {
      // 50
      const int kdo = n / 2 + 1;
      double ct = 1.0;
      double st = 0.0;
      double sum = 0.5 * cp[0];
      for (int kp1 = 2; kp1 <= kdo; ++kp1) {
        const double cth = cdt * ct - sdt * st;
        st = sdt * ct + cdt * st;
        ct = cth;
        sum += cp[static_cast<std::size_t>(kp1 - 1)] * ct;
      }
      return sum;
    }
    // 70
    const int kdo = n / 2;
    double ct = 1.0;
    double st = 0.0;
    double sum = 0.0;
    for (int k = 1; k <= kdo; ++k) {
      const double cth = cdt * ct - sdt * st;
      st = sdt * ct + cdt * st;
      ct = cth;
      sum += cp[static_cast<std::size_t>(k - 1)] * st;
    }
    return sum;
  }
  const int kdo = (n + 1) / 2;
  double ct = std::cos(theta);
  double st = -std::sin(theta);
  double sum = 0.0;
  if (mmod <= 0) {
    // 100
    for (int k = 1; k <= kdo; ++k) {
      const double cth = cdt * ct - sdt * st;
      st = sdt * ct + cdt * st;
      ct = cth;
      sum += cp[static_cast<std::size_t>(k - 1)] * ct;
    }
    return sum;
  }
  // 120
  for (int k = 1; k <= kdo; ++k) {
    const double cth = cdt * ct - sdt * st;
    st = sdt * ct + cdt * st;
    ct = cth;
    sum += cp[static_cast<std::size_t>(k - 1)] * st;
  }
  return sum;
}

namespace {

// 3D [nlat+1][20][3], index 0 unused, aligned with Fortran p/hough.
struct LatTable {
  std::vector<double> v;
  int nlat = 0;
  LatTable() = default;
  LatTable(int nlat_in)
      : v(static_cast<std::size_t>(nlat_in + 1) * 20 * 3, 0.0), nlat(nlat_in) {}
  double& operator()(int j, int k, int d) {
    return v[(static_cast<std::size_t>(j) * 20 + k) * 3 + d];
  }
};

constexpr double kSemiB[5][19] = {
    {0.969152, 0.0, -0.245226, 0.0, 0.024633, 0.0, -0.001292, 0.0, 0.000042,
     0.0, -0.000001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {0.0, 0.909763, 0.0, -0.408934, 0.0, 0.071127, 0.0, -0.006673, 0.0,
     0.000394, 0.0, -0.000016, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {0.216046, 0.0, 0.798445, 0.0, -0.543993, 0.0, 0.139613, 0.0, -0.019654,
     0.0, 0.001772, 0.0, -0.000112, 0.0, 0.000005, 0.0, 0.0, 0.0, 0.0},
    {0.0, 0.342113, 0.0, 0.645517, 0.0, -0.643189, 0.0, 0.225090, 0.0,
     -0.043345, 0.0, 0.005401, 0.0, -0.000476, 0.0, 0.000031, 0.0, -0.000002,
     0.0},
    {0.093838, 0.0, 0.421218, 0.0, 0.464159, 0.0, -0.699495, 0.0, 0.320141, 0.0,
     -0.079831, 0.0, 0.012932, 0.0, -0.001490, 0.0, 0.000129, 0.0, -0.000009},
};

}  // namespace
constexpr double kDiB[19] = {0.282710,  0.0, -0.638229, 0.0, 0.620521,  0.0,
                             -0.336408, 0.0, 0.117021,  0.0, -0.028332, 0.0,
                             0.005042,  0.0, -0.000686, 0.0, 0.000074,  0.0,
                             -0.000006};
constexpr double kSemiRl[5] = {7.8519e5, 3.6665e5, 2.1098e5, 1.3671e5,
                               0.9565e5};
constexpr double kDiRl = 0.6909e5;

HoughProfiles BuildSemidiurnalTide(const std::array<double, 10>& tide,
                                   const HoughGrid& grid,
                                   const HoughConsts& co) {
  constexpr int kNalf = 19;
  constexpr int kMalf = 2;
  HoughProfiles out;
  out.t.assign(static_cast<std::size_t>(grid.nlat + 1), {0.0, 0.0});
  out.u.assign(static_cast<std::size_t>(grid.nlat + 1), {0.0, 0.0});
  out.v.assign(static_cast<std::size_t>(grid.nlat + 1), {0.0, 0.0});
  out.z.assign(static_cast<std::size_t>(grid.nlat + 1), {0.0, 0.0});
  out.bnd.assign(static_cast<std::size_t>(grid.nlonp4 + 1), {0.0, 0.0});
  // Longitude wave (computed even when tide is all zeros; multiplying zero profile still yields zero, matching original).
  const double rlamda = -2.0 * grid.dlamda;
  const std::complex<double> ci(0.0, 1.0);
  out.bnd[1] = std::exp(ci * 2.0 * rlamda);
  const std::complex<double> expdlm = std::exp(ci * 2.0 * grid.dlamda);
  for (int i = 2; i <= grid.nlonp4; ++i) {
    out.bnd[static_cast<std::size_t>(i)] =
        out.bnd[static_cast<std::size_t>(i - 1)] * expdlm;
  }
  bool allzero = true;
  for (double v : tide) {
    if (v != 0.0) {
      allzero = false;
      break;
    }
  }
  if (allzero) return out;
  const double t0_1 = co.tbound;
  const double t0_2 = co.tbound + co.dz * co.tgrad;
  std::complex<double> zee[6] = {};
  std::complex<double> cl[6] = {};
  for (int n = 1; n <= 5; ++n) {
    const double bhour = tide[static_cast<std::size_t>(n - 1 + 5)];
    zee[n] = tide[static_cast<std::size_t>(n - 1)] *
             std::exp(ci * co.pi * bhour / 6.0);
    cl[n] = std::sqrt(std::complex<double>(
                co.gask / (co.atm_amu * co.grav * kSemiRl[n - 1]) *
                        (t0_1 * 2.0 / 7.0 + (t0_2 - t0_1) / co.dz) -
                    0.25,
                0.0)) -
            0.5 * ci;
  }
  const int jm = 2 * grid.nlat + 1;
  LatTable p(grid.nlat);
  std::vector<double> ptjm(static_cast<std::size_t>(jm), 0.0);
  for (int n = 2; n <= kNalf + 1; ++n) {
    const int nm1 = n - 1;
    for (int m = 2; m <= kMalf + 1; ++m) {
      const int mm1 = m - 1;
      const std::vector<double> cp = HoughAlfk(n, m);
      for (int j = 1; j <= jm; ++j) {
        const double theta = (j - 1) * co.pi / (jm - 1);
        ptjm[static_cast<std::size_t>(j - 1)] = HoughLfpt(n, m, theta, cp);
      }
      for (int j = 1; j <= grid.nlat; ++j) {
        p(j, nm1, mm1) =
            ptjm[static_cast<std::size_t>(2 * (grid.nlat + 1 - j) - 1)];
      }
    }
    const double scl = std::sqrt(static_cast<double>(n * (n + 1) - 6));
    for (int j = 1; j <= grid.nlat; ++j) {
      // Left-associative: sqrt(..)*p - 2*tn*p (tn is tan(phi), cons value).
      p(j, nm1, 2) =
          scl * p(j, nm1, 2) -
          2.0 * grid.tanphi[static_cast<std::size_t>(j)] * p(j, nm1, 1);
    }
  }
  // hough(j,l,ld) = sum_k p(j,k,ld) * b(l,k).
  LatTable hough(grid.nlat);
  std::vector<double> xdot(19), ydot(19);
  for (int l = 1; l <= 5; ++l) {
    for (int ld = 1; ld <= 2; ++ld) {
      for (int j = 1; j <= grid.nlat; ++j) {
        for (int k = 1; k <= 19; ++k) {
          xdot[static_cast<std::size_t>(k - 1)] = p(j, k, ld);
          ydot[static_cast<std::size_t>(k - 1)] = kSemiB[l - 1][k - 1];
        }
        hough(j, l, ld) = HoughSddot(xdot, ydot);
      }
    }
  }
  std::vector<std::complex<double>> dzb(static_cast<std::size_t>(grid.nlat + 1),
                                        {0.0, 0.0});
  for (int l = 1; l <= 5; ++l) {
    for (int j = 1; j <= grid.nlat; ++j) {
      out.z[static_cast<std::size_t>(j)] += zee[l] * hough(j, l, 1);
      dzb[static_cast<std::size_t>(j)] += zee[l] * hough(j, l, 2);
      out.t[static_cast<std::size_t>(j)] +=
          ci * co.atm_amu * co.grav / co.gask * zee[l] * cl[l] * hough(j, l, 1);
    }
  }
  for (int j = 1; j <= grid.nlat; ++j) {
    const double csj = grid.cs[static_cast<std::size_t>(j)];
    const double corj = grid.cor[static_cast<std::size_t>(j)];
    out.u[static_cast<std::size_t>(j)] =
        co.freq_semidi * co.re *
        (1.0 - (corj / co.freq_semidi) * (corj / co.freq_semidi));
    out.v[static_cast<std::size_t>(j)] =
        ci * co.grav *
        (dzb[static_cast<std::size_t>(j)] -
         2.0 * corj / (co.freq_semidi * csj) *
             out.z[static_cast<std::size_t>(j)]) /
        out.u[static_cast<std::size_t>(j)];
    out.u[static_cast<std::size_t>(j)] =
        co.grav *
        (corj / co.freq_semidi * dzb[static_cast<std::size_t>(j)] -
         2.0 / csj * out.z[static_cast<std::size_t>(j)]) /
        out.u[static_cast<std::size_t>(j)];
  }
  return out;
}

HoughProfiles BuildDiurnalTide(const std::array<double, 2>& tide2,
                               const HoughGrid& grid, const HoughConsts& co) {
  HoughProfiles out;
  out.t.assign(static_cast<std::size_t>(grid.nlat + 1), {0.0, 0.0});
  out.u.assign(static_cast<std::size_t>(grid.nlat + 1), {0.0, 0.0});
  out.v.assign(static_cast<std::size_t>(grid.nlat + 1), {0.0, 0.0});
  out.z.assign(static_cast<std::size_t>(grid.nlat + 1), {0.0, 0.0});
  out.bnd.assign(static_cast<std::size_t>(grid.nlonp4 + 1), {0.0, 0.0});
  const std::complex<double> ci(0.0, 1.0);
  const double rlamda = -2.0 * grid.dlamda;
  out.bnd[1] = std::exp(ci * rlamda);
  const std::complex<double> expdlm = std::exp(ci * grid.dlamda);
  for (int i = 2; i <= grid.nlonp4; ++i) {
    out.bnd[static_cast<std::size_t>(i)] =
        out.bnd[static_cast<std::size_t>(i - 1)] * expdlm;
  }
  if (tide2[0] == 0.0 && tide2[1] == 0.0) return out;
  const double t0_1 = co.tbound;
  const double t0_2 = co.tbound + co.dz * co.tgrad;
  constexpr double kPik = 3.14159265358979312;
  const std::complex<double> zee =
      tide2[0] * std::exp(ci * kPik * tide2[1] / 12.0);
  const std::complex<double> cl =
      std::sqrt(std::complex<double>(
          co.gask / (co.atm_amu * co.grav * kDiRl) *
                  (t0_1 * 2.0 / 7.0 + (t0_2 - t0_1) / co.dz) -
              0.25,
          0.0)) -
      0.5 * ci;
  const int jm = 2 * grid.nlat + 1;
  LatTable p(grid.nlat);
  std::vector<double> ptjm(static_cast<std::size_t>(jm), 0.0);
  for (int n = 1; n <= 19; ++n) {
    for (int m = 1; m <= 2; ++m) {
      const std::vector<double> cp = HoughAlfk(n, m);
      for (int j = 1; j <= jm; ++j) {
        const double theta = (j - 1) * co.pi / (jm - 1);
        ptjm[static_cast<std::size_t>(j - 1)] = HoughLfpt(n, m, theta, cp);
      }
      for (int j = 1; j <= grid.nlat; ++j) {
        p(j, n, m) =
            ptjm[static_cast<std::size_t>(2 * (grid.nlat + 1 - j) - 1)];
      }
    }
    const double scl = std::sqrt(static_cast<double>(n * (n + 1) - 2));
    for (int j = 1; j <= grid.nlat; ++j) {
      p(j, n, 2) = scl * p(j, n, 2) -
                   grid.tanphi[static_cast<std::size_t>(j)] * p(j, n, 1);
    }
  }
  LatTable hough(grid.nlat);
  std::vector<double> xdot(19), ydot(19);
  for (int ld = 1; ld <= 2; ++ld) {
    for (int j = 1; j <= grid.nlat; ++j) {
      for (int k = 1; k <= 19; ++k) {
        xdot[static_cast<std::size_t>(k - 1)] = p(j, k, ld);
        ydot[static_cast<std::size_t>(k - 1)] = kDiB[k - 1];
      }
      // Original hough(j,1,ld); second dimension only has l=1.
      hough(j, 1, ld) = HoughSddot(xdot, ydot);
    }
  }
  std::vector<std::complex<double>> dzb(static_cast<std::size_t>(grid.nlat + 1),
                                        {0.0, 0.0});
  for (int j = 1; j <= grid.nlat; ++j) {
    out.z[static_cast<std::size_t>(j)] = zee * hough(j, 1, 1);
    dzb[static_cast<std::size_t>(j)] = zee * hough(j, 1, 2);
    out.t[static_cast<std::size_t>(j)] =
        ci * co.atm_amu * co.grav / co.gask * zee * cl * hough(j, 1, 1);
  }
  for (int j = 1; j <= grid.nlat; ++j) {
    const double csj = grid.cs[static_cast<std::size_t>(j)];
    const double corj = grid.cor[static_cast<std::size_t>(j)];
    out.u[static_cast<std::size_t>(j)] =
        0.5 * co.freq_semidi * co.re *
        (1.0 - (2.0 * corj / co.freq_semidi) * (2.0 * corj / co.freq_semidi));
    out.v[static_cast<std::size_t>(j)] =
        ci * co.grav *
        (dzb[static_cast<std::size_t>(j)] -
         corj / (0.5 * co.freq_semidi * csj) *
             out.z[static_cast<std::size_t>(j)]) /
        out.u[static_cast<std::size_t>(j)];
    out.u[static_cast<std::size_t>(j)] =
        co.grav *
        (corj / (0.5 * co.freq_semidi) * dzb[static_cast<std::size_t>(j)] -
         1.0 / csj * out.z[static_cast<std::size_t>(j)]) /
        out.u[static_cast<std::size_t>(j)];
  }
  return out;
}

void AddHoughTide(const HoughProfiles& prof, bool semidiurnal,
                  std::int64_t iter, double step_seconds, const HoughConsts& co,
                  int nlonp4, int nlat, std::vector<double>& tn,
                  std::vector<double>& un, std::vector<double>& vn,
                  std::vector<double>& z) {
  const std::complex<double> ci(0.0, 1.0);
  const double freq = semidiurnal ? co.freq_semidi : 0.5 * co.freq_semidi;
  const double phase_t = freq * step_seconds * static_cast<double>(iter);
  const double phase_uv = freq * step_seconds * static_cast<double>(iter);
  const std::complex<double> t_expt = std::exp(ci * phase_t);
  const std::complex<double> uvz_expt = std::exp(ci * phase_uv);
  for (int j = 1; j <= nlat; ++j) {
    for (int i = 1; i <= nlonp4; ++i) {
      const std::size_t f =
          static_cast<std::size_t>(i - 1) +
          static_cast<std::size_t>(nlonp4) * static_cast<std::size_t>(j - 1);
      const std::complex<double> bnd = prof.bnd[static_cast<std::size_t>(i)];
      tn[f] += (prof.t[static_cast<std::size_t>(j)] * bnd * t_expt).real();
      un[f] += (prof.u[static_cast<std::size_t>(j)] * bnd * uvz_expt).real();
      vn[f] += (prof.v[static_cast<std::size_t>(j)] * bnd * uvz_expt).real();
      z[f] += (prof.z[static_cast<std::size_t>(j)] * bnd * uvz_expt).real();
    }
  }
}

}  // namespace tiegcm