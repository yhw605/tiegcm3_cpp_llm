#include "current_density.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace tiegcm {
namespace {

constexpr double kPiDyn = 3.14159265358979312;

std::size_t I2(int nmlonp1, int i, int j) {
  return static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
}

std::size_t I3(int nmlonp1, int nmlev, int i, int j, int k) {
  return (I2(nmlonp1, i, j) * static_cast<std::size_t>(nmlev)) + (k - 1);
}

double RowSum(const std::vector<double>& field, int nmlonp1, int j, int n) {
  const std::size_t base = static_cast<std::size_t>(j - 1) * nmlonp1;
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    sum += field[base + static_cast<std::size_t>(i)];
  }
  return sum;
}

// nsstencil + nscnm (current.F90:261-467). nscoef accumulates across four
// calls, so it is not zeroed here. array allows i = 0 and nmlonp1+1 (halo cols).
void AddStencil(const std::vector<double>& zigm, int nmlonp1, int nmlat,
                int nmlath, int ncoef, std::vector<double>* nscoef) {
  const int width = nmlonp1 + 2;
  std::vector<double> array(static_cast<std::size_t>(width) * nmlat, 0.0);
  auto at = [&](int i, int j) -> double& {
    return array[static_cast<std::size_t>(j - 1) * width + i];
  };
  for (int j = 1; j <= nmlat; ++j) {
    for (int i = 1; i <= nmlonp1; ++i) {
      at(i, j) = zigm[I2(nmlonp1, i, j)];
    }
    at(0, j) = at(nmlonp1 - 1, j);
    at(nmlonp1 + 1, j) = at(2, j);
  }
  auto acc = [&](int i, int j, int n, double term) {
    (*nscoef)[((static_cast<std::size_t>(n - 1) * nmlat + (j - 1)) * nmlonp1) +
              (i - 1)] += term;
  };
  if (ncoef == 1) {
    for (int j = 2; j <= nmlath - 1; ++j) {
      const int jn = nmlath + j - 1;
      const int js = nmlath - j + 1;
      for (int i = 1; i <= nmlonp1; ++i) {
        acc(i, jn, 1, 0.5 * (at(i, jn) + at(i + 1, jn)));
        acc(i, jn, 5, 0.5 * (at(i, jn) + at(i - 1, jn)));
        acc(i, jn, 9, -0.5 * (at(i + 1, jn) + 2.0 * at(i, jn) + at(i - 1, jn)));
        acc(i, js, 1, 0.5 * (at(i, js) + at(i + 1, js)));
        acc(i, js, 5, 0.5 * (at(i, js) + at(i - 1, js)));
        acc(i, js, 9, -0.5 * (at(i + 1, js) + 2.0 * at(i, js) + at(i - 1, js)));
      }
    }
    for (int i = 1; i <= nmlonp1; ++i) {
      acc(i, nmlath, 1, 0.5 * (at(i, nmlath) + at(i + 1, nmlath)));
      acc(i, nmlath, 5, 0.5 * (at(i, nmlath) + at(i - 1, nmlath)));
      acc(i, nmlath, 9,
          -0.5 * (at(i + 1, nmlath) + 2.0 * at(i, nmlath) + at(i - 1, nmlath)));
    }
  } else if (ncoef == 2) {
    for (int j = 2; j <= nmlath - 1; ++j) {
      const int jn = nmlath + j - 1;
      const int js = nmlath - j + 1;
      for (int i = 1; i <= nmlonp1; ++i) {
        acc(i, jn, 2, 0.5 * (at(i, jn) + at(i + 1, jn)));
        acc(i, jn, 4, -0.5 * (at(i, jn) + at(i - 1, jn)));
        acc(i, jn, 6, 0.5 * (at(i, jn) + at(i - 1, jn)));
        acc(i, jn, 8, -0.5 * (at(i, jn) + at(i + 1, jn)));
        acc(i, jn, 3, 0.5 * (-at(i - 1, jn) + at(i + 1, jn)));
        acc(i, jn, 7, -0.5 * (-at(i - 1, jn) + at(i + 1, jn)));
        acc(i, js, 2, 0.5 * (at(i, js) + at(i + 1, js)));
        acc(i, js, 4, -0.5 * (at(i, js) + at(i - 1, js)));
        acc(i, js, 6, 0.5 * (at(i, js) + at(i - 1, js)));
        acc(i, js, 8, -0.5 * (at(i, js) + at(i + 1, js)));
        acc(i, js, 3, 0.5 * (-at(i - 1, js) + at(i + 1, js)));
        acc(i, js, 7, -0.5 * (-at(i - 1, js) + at(i + 1, js)));
      }
    }
  } else if (ncoef == 3) {
    for (int j = 3; j <= nmlath - 1; ++j) {
      const int jn = nmlath + j - 1;
      const int js = nmlath - j + 1;
      for (int i = 1; i <= nmlonp1; ++i) {
        acc(i, jn, 2, 0.5 * (at(i, jn) + at(i, jn + 1)));
        acc(i, jn, 4, -0.5 * (at(i, jn) + at(i, jn + 1)));
        acc(i, jn, 6, 0.5 * (at(i, jn) + at(i, jn - 1)));
        acc(i, jn, 8, -0.5 * (at(i, jn) + at(i, jn - 1)));
        acc(i, jn, 1, 0.5 * (at(i, jn + 1) - at(i, jn - 1)));
        acc(i, jn, 5, -0.5 * (at(i, jn + 1) - at(i, jn - 1)));
        acc(i, js, 8, -0.5 * (at(i, js) + at(i, js + 1)));
        acc(i, js, 6, 0.5 * (at(i, js) + at(i, js + 1)));
        acc(i, js, 4, -0.5 * (at(i, js) + at(i, js - 1)));
        acc(i, js, 2, 0.5 * (at(i, js) + at(i, js - 1)));
        acc(i, js, 1, -0.5 * (at(i, js + 1) - at(i, js - 1)));
        acc(i, js, 5, 0.5 * (at(i, js + 1) - at(i, js - 1)));
      }
    }
    {
      const int j = 2;
      const int jn = nmlath + j - 1;
      const int js = nmlath - j + 1;
      for (int i = 1; i <= nmlonp1; ++i) {
        acc(i, jn, 2, 0.5 * (at(i, jn) + at(i, jn + 1)));
        acc(i, jn, 4, -0.5 * (at(i, jn) + at(i, jn + 1)));
        acc(i, jn, 6, 0.5 * (at(i, jn) - at(i, jn - 1)));
        acc(i, jn, 8, -0.5 * (at(i, jn) - at(i, jn - 1)));
        acc(i, jn, 1, 0.5 * (at(i, jn + 1) + at(i, jn - 1)));
        acc(i, jn, 5, -0.5 * (at(i, jn + 1) + at(i, jn - 1)));
        acc(i, js, 8, -0.5 * (at(i, js) - at(i, js + 1)));
        acc(i, js, 6, 0.5 * (at(i, js) - at(i, js + 1)));
        acc(i, js, 4, -0.5 * (at(i, js) + at(i, js - 1)));
        acc(i, js, 2, 0.5 * (at(i, js) + at(i, js - 1)));
        acc(i, js, 1, -0.5 * (-at(i, js + 1) - at(i, js - 1)));
        acc(i, js, 5, 0.5 * (-at(i, js + 1) - at(i, js - 1)));
      }
    }
    {
      const int jn = nmlath;
      const int js = nmlath;
      for (int i = 1; i <= nmlonp1; ++i) {
        acc(i, jn, 2, 0.25 * (-at(i, jn) + at(i, jn + 1)));
        acc(i, jn, 4, -0.25 * (-at(i, jn) + at(i, jn + 1)));
        acc(i, jn, 1, 0.25 * (-at(i, jn) + at(i, jn + 1)));
        acc(i, jn, 5, -0.25 * (-at(i, jn) + at(i, jn + 1)));
        acc(i, jn, 2, 0.25 * (-at(i, js) + at(i, js - 1)));
        acc(i, jn, 4, -0.25 * (-at(i, js) + at(i, js - 1)));
        acc(i, jn, 1, -0.25 * (at(i, js) - at(i, js - 1)));
        acc(i, jn, 5, 0.25 * (at(i, js) - at(i, js - 1)));
      }
    }
  } else if (ncoef == 4) {
    for (int j = 2; j <= nmlath - 1; ++j) {
      const int jn = nmlath + j - 1;
      const int js = nmlath - j + 1;
      for (int i = 1; i <= nmlonp1; ++i) {
        acc(i, jn, 3, 0.5 * (at(i, jn) + at(i, jn + 1)));
        acc(i, jn, 7, 0.5 * (at(i, jn) + at(i, jn - 1)));
        acc(i, jn, 9, -0.5 * (at(i, jn - 1) + 2.0 * at(i, jn) + at(i, jn + 1)));
        acc(i, js, 7, 0.5 * (at(i, js) + at(i, js + 1)));
        acc(i, js, 3, 0.5 * (at(i, js) + at(i, js - 1)));
        acc(i, js, 9, -0.5 * (at(i, js - 1) + 2.0 * at(i, js) + at(i, js + 1)));
      }
    }
    const int jn = nmlath;
    const int js = nmlath;
    for (int i = 1; i <= nmlonp1; ++i) {
      acc(i, jn, 3, 0.25 * (at(i, jn) + at(i, jn + 1)));
      acc(i, jn, 9, -0.25 * (at(i, jn) + at(i, jn + 1)));
      acc(i, jn, 3, 0.25 * (at(i, js) + at(i, js - 1)));
      acc(i, jn, 9, -0.25 * (at(i, js - 1) + at(i, js)));
    }
  }
}

void ApplyRow(const std::vector<double>& coef, const std::vector<double>& phim,
              int nmlonp1, int nmlat, int i, int j, int i_east, int i_west,
              int j_north, int j_south, std::vector<double>* jqr) {
  auto c = [&](int n) {
    return coef[((static_cast<std::size_t>(n - 1) * nmlat + (j - 1)) *
                 nmlonp1) +
                (i - 1)];
  };
  auto p = [&](int ii, int jj) { return phim[I2(nmlonp1, ii, jj)]; };
  (*jqr)[I2(nmlonp1, i, j)] = c(1) * p(i_east, j) + c(2) * p(i_east, j_north) +
                              c(3) * p(i, j_north) + c(4) * p(i_west, j_north) +
                              c(5) * p(i_west, j) + c(6) * p(i_west, j_south) +
                              c(7) * p(i, j_south) + c(8) * p(i_east, j_south) +
                              c(9) * p(i, j) - c(10);
}

}  // namespace

std::expected<ConductanceCurrent, std::string> ConductanceCurrentFromPotential(
    const ConductanceCurrentInput& in) {
  const int nmlat = in.nmlat;
  const int nmlon = in.nmlon;
  const int nmlonp1 = nmlon + 1;
  const int nmlath = (nmlat + 1) / 2;
  if (nmlat < 5 || nmlon < 4 || nmlath < 3) {
    return std::unexpected("电流系数：磁网格过小");
  }
  const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * nmlat;
  const std::vector<double>* fields[] = {&in.zigm11, &in.zigm22, &in.zigmc,
                                         &in.zigm2,  &in.rim1,   &in.rim2,
                                         &in.phim};
  for (const std::vector<double>* field : fields) {
    if (field->size() != n2) {
      return std::unexpected("电流系数：二维场尺寸应为 (nmlon+1)*nmlat");
    }
  }
  if (static_cast<int>(in.ylatm.size()) != nmlat ||
      static_cast<int>(in.dt0dts.size()) != nmlat ||
      static_cast<int>(in.rcos0s.size()) != nmlat) {
    return std::unexpected("电流系数：ylatm/dt0dts/rcos0s 尺寸应为 nmlat");
  }

  const double pi = 4.0 * std::atan(1.0);
  const double dlatm = kPiDyn / static_cast<double>(nmlat - 1);
  const double dlonm = 2.0 * kPiDyn / static_cast<double>(nmlon);
  std::vector<double> cs(static_cast<std::size_t>(nmlat));
  for (int j = 1; j <= nmlat; ++j) {
    cs[j - 1] = std::cos(-pi / 2.0 + (j - 1) * dlatm);
  }

  const double dfac = 4.0 * dlatm * dlonm;
  std::vector<double> nszigmc(n2, 0.0), nszigm2(n2, 0.0), nszigm11(n2, 0.0),
      nszigm22(n2, 0.0), nsrhs(n2, 0.0);
  for (int j = 2; j <= nmlat - 1; ++j) {
    const double dfac1n = cs[j - 1] / (dlatm * dlatm);
    const double dfac2n = cs[j - 1] * dlonm * dlonm;
    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t a = I2(nmlonp1, i, j);
      nszigmc[a] = -in.zigmc[a];
      nszigmc[a] = (nszigmc[a] + in.zigm2[a]) / dfac;
      nszigm2[a] = nszigmc[a] - 2.0 * in.zigm2[a] / dfac;
      nszigm22[a] = in.zigm22[a] * dfac1n;
      nszigm11[a] = in.zigm11[a] / dfac2n;
    }
  }
  for (int i = 1; i <= nmlonp1; ++i) {
    const std::size_t a = I2(nmlonp1, i, nmlath);
    nszigmc[a] = -nszigmc[a];
    nszigm2[a] = -nszigm2[a];
  }
  const double dfac1n = cs[nmlat - 1] / (dlatm * dlatm);
  const double dfac1s = cs[0] / (dlatm * dlatm);
  for (int i = 1; i <= nmlonp1; ++i) {
    const std::size_t north = I2(nmlonp1, i, nmlat);
    const std::size_t south = I2(nmlonp1, i, 1);
    nszigmc[north] = -in.zigmc[north];
    nszigmc[north] = (nszigmc[north] + in.zigm2[north]) / dfac;
    nszigm2[north] = nszigmc[north] - 2.0 * in.zigm2[north] / dfac;
    nszigm22[north] = in.zigm22[north] * dfac1n;
    nszigmc[south] = -in.zigmc[south];
    nszigmc[south] = (nszigmc[south] + in.zigm2[south]) / dfac;
    nszigm2[south] = nszigmc[south] - 2.0 * in.zigm2[south] / dfac;
    nszigm22[south] = in.zigm22[south] * dfac1s;
  }

  std::vector<double> nscoef(n2 * 10, 0.0);
  AddStencil(nszigm11, nmlonp1, nmlat, nmlath, 1, &nscoef);
  AddStencil(nszigm22, nmlonp1, nmlat, nmlath, 4, &nscoef);
  AddStencil(nszigmc, nmlonp1, nmlat, nmlath, 2, &nscoef);
  AddStencil(nszigm2, nmlonp1, nmlat, nmlath, 3, &nscoef);
  for (int i = 1; i <= nmlonp1; ++i) {
    for (int n = 1; n <= 8; ++n) {
      nscoef[((static_cast<std::size_t>(n - 1) * nmlat + (nmlat - 1)) *
              nmlonp1) +
             (i - 1)] = 0.0;
      nscoef[((static_cast<std::size_t>(n - 1) * nmlat) * nmlonp1) + (i - 1)] =
          0.0;
    }
    nscoef[((static_cast<std::size_t>(8) * nmlat + (nmlat - 1)) * nmlonp1) +
           (i - 1)] = 0.5;
    nscoef[(static_cast<std::size_t>(8) * nmlat * nmlonp1) + (i - 1)] = 0.5;
  }
  for (int j = 2; j <= nmlat - 1; ++j) {
    for (int n = 1; n <= 9; ++n) {
      for (int i = 1; i <= nmlonp1; ++i) {
        nscoef[((static_cast<std::size_t>(n - 1) * nmlat + (j - 1)) * nmlonp1) +
               (i - 1)] /= cs[j - 1];
      }
    }
  }

  for (int js = 2; js <= nmlath - 1; ++js) {
    const int jn = js + nmlath - 1;
    for (int i = 2; i <= nmlon - 1; ++i) {
      nsrhs[I2(nmlonp1, i, js)] =
          0.5 / (dlonm * cs[js - 1]) *
          (in.rim1[I2(nmlonp1, i + 1, js)] - in.rim1[I2(nmlonp1, i - 1, js)]);
      nsrhs[I2(nmlonp1, i, jn)] =
          0.5 / (dlonm * cs[jn - 1]) *
          (in.rim1[I2(nmlonp1, i + 1, jn)] - in.rim1[I2(nmlonp1, i - 1, jn)]);
    }
    nsrhs[I2(nmlonp1, 1, js)] =
        0.5 / (dlonm * cs[js - 1]) *
        (in.rim1[I2(nmlonp1, 2, js)] - in.rim1[I2(nmlonp1, nmlon, js)]);
    nsrhs[I2(nmlonp1, 1, jn)] =
        0.5 / (dlonm * cs[jn - 1]) *
        (in.rim1[I2(nmlonp1, 2, jn)] - in.rim1[I2(nmlonp1, nmlon, jn)]);
    nsrhs[I2(nmlonp1, nmlon, js)] =
        0.5 / (dlonm * cs[js - 1]) *
        (in.rim1[I2(nmlonp1, 1, js)] - in.rim1[I2(nmlonp1, nmlon - 1, js)]);
    nsrhs[I2(nmlonp1, nmlon, jn)] =
        0.5 / (dlonm * cs[jn - 1]) *
        (in.rim1[I2(nmlonp1, 1, jn)] - in.rim1[I2(nmlonp1, nmlon - 1, jn)]);
  }
  for (int js = 2; js <= nmlath - 1; ++js) {
    const int jn = js + nmlath - 1;
    for (int i = 1; i <= nmlon; ++i) {
      nsrhs[I2(nmlonp1, i, js)] -=
          0.5 / (dlatm * cs[js - 1]) *
          (in.rim2[I2(nmlonp1, i, js + 1)] * cs[js] -
           in.rim2[I2(nmlonp1, i, js - 1)] * cs[js - 2]);
      nsrhs[I2(nmlonp1, i, jn)] +=
          0.5 / (dlatm * cs[jn - 1]) *
          (in.rim2[I2(nmlonp1, i, jn + 1)] * cs[jn] -
           in.rim2[I2(nmlonp1, i, jn - 1)] * cs[jn - 2]);
    }
  }
  const double nmlon_real = static_cast<double>(nmlon);
  nsrhs[I2(nmlonp1, 1, nmlat)] = -2.0 / nmlon_real *
                                 RowSum(in.rim2, nmlonp1, nmlat - 1, nmlon) /
                                 cs[nmlat - 2];
  nsrhs[I2(nmlonp1, 1, 1)] =
      -2.0 / nmlon_real * RowSum(in.rim2, nmlonp1, 2, nmlon) / cs[1];
  for (int i = 1; i <= nmlonp1; ++i) {
    nsrhs[I2(nmlonp1, i, nmlat)] = nsrhs[I2(nmlonp1, 1, nmlat)];
    nsrhs[I2(nmlonp1, i, 1)] = nsrhs[I2(nmlonp1, 1, 1)];
  }
  const int je = nmlath;
  auto equator_rhs = [&](int i, int i_east, int i_west) {
    double value =
        0.5 / dlonm *
        (in.rim1[I2(nmlonp1, i_east, je)] - in.rim1[I2(nmlonp1, i_west, je)]);
    value += 1.0 / dlatm *
             (cs[je - 1] * in.rim2[I2(nmlonp1, i, je)] +
              cs[je] * in.rim2[I2(nmlonp1, i, je + 1)]);
    value += 1.0 / dlatm *
             (cs[je - 1] * in.rim2[I2(nmlonp1, i, je)] +
              cs[je - 2] * in.rim2[I2(nmlonp1, i, je - 1)]);
    nsrhs[I2(nmlonp1, i, je)] = 0.5 * value;
  };
  equator_rhs(1, 2, nmlon);
  for (int i = 2; i <= nmlon - 1; ++i) {
    equator_rhs(i, i + 1, i - 1);
  }
  equator_rhs(nmlon, 1, nmlon - 1);
  for (int j = 1; j <= nmlat; ++j) {
    nsrhs[I2(nmlonp1, nmlonp1, j)] = nsrhs[I2(nmlonp1, 1, j)];
  }
  const double radius_m = in.r0 * in.length_to_m;
  for (double& value : nsrhs) {
    value *= radius_m;
  }
  for (std::size_t a = 0; a < n2; ++a) {
    nscoef[(static_cast<std::size_t>(9) * nmlat * nmlonp1) + a] = nsrhs[a];
  }
  for (int i = 1; i <= nmlonp1; ++i) {
    nscoef[(static_cast<std::size_t>(9) * nmlat + (nmlat - 1)) * nmlonp1 +
           (i - 1)] = 0.5;
    nscoef[static_cast<std::size_t>(9) * nmlat * nmlonp1 + (i - 1)] = 0.5;
  }

  std::vector<double> jqr(n2, 0.0);
  for (int j = 2; j <= nmlath - 1; ++j) {
    const int jn = nmlath + j - 1;
    const int js = nmlath - j + 1;
    ApplyRow(nscoef, in.phim, nmlonp1, nmlat, 1, jn, 2, nmlon, jn + 1, jn - 1,
             &jqr);
    ApplyRow(nscoef, in.phim, nmlonp1, nmlat, 1, js, 2, nmlon, js - 1, js + 1,
             &jqr);
  }
  for (int i = 2; i <= nmlonp1 - 1; ++i) {
    for (int j = 2; j <= nmlath - 1; ++j) {
      const int jn = nmlath + j - 1;
      const int js = nmlath - j + 1;
      ApplyRow(nscoef, in.phim, nmlonp1, nmlat, i, jn, i + 1, i - 1, jn + 1,
               jn - 1, &jqr);
      ApplyRow(nscoef, in.phim, nmlonp1, nmlat, i, js, i + 1, i - 1, js - 1,
               js + 1, &jqr);
    }
  }
  for (int j = 2; j <= nmlath - 1; ++j) {
    const int jn = nmlath + j - 1;
    const int js = nmlath - j + 1;
    ApplyRow(nscoef, in.phim, nmlonp1, nmlat, nmlonp1, jn, 2, nmlon, jn + 1,
             jn - 1, &jqr);
    ApplyRow(nscoef, in.phim, nmlonp1, nmlat, nmlonp1, js, 2, nmlon, js - 1,
             js + 1, &jqr);
  }
  jqr[I2(nmlonp1, 1, 1)] = RowSum(jqr, nmlonp1, 2, nmlon) / nmlon_real;
  jqr[I2(nmlonp1, 1, nmlat)] =
      RowSum(jqr, nmlonp1, nmlat - 1, nmlon) / nmlon_real;
  for (int i = 1; i <= nmlonp1; ++i) {
    jqr[I2(nmlonp1, i, 1)] = jqr[I2(nmlonp1, 1, 1)];
    jqr[I2(nmlonp1, i, nmlat)] = jqr[I2(nmlonp1, 1, nmlat)];
  }

  const double ten_deg = pi / 18.0;
  int jmin = 0;
  int jmax = 0;
  double lmin = 0.0;
  double lmax = 0.0;
  for (int j = 1; j <= nmlat; ++j) {
    const double lat = in.ylatm[j - 1];
    if (lat <= -ten_deg) {
      lmin = lat;
      jmin = j;
    } else if (lat > ten_deg) {
      lmax = lat;
      jmax = j;
      break;
    }
  }
  if (jmin == 0 || jmax == 0) {
    return std::unexpected("电流系数：磁纬没有跨过 ±10°");
  }
  const double r0sq = radius_m * radius_m;
  const double facmax = in.dt0dts[jmax - 1] / r0sq * in.rcos0s[jmax - 1];
  for (int j = 1; j <= nmlat; ++j) {
    const double fac = in.dt0dts[j - 1] / r0sq * in.rcos0s[j - 1];
    const double lat = in.ylatm[j - 1];
    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t a = I2(nmlonp1, i, j);
      if (j > jmin && j < jmax) {
        const double pol =
            (jqr[I2(nmlonp1, i, jmin)] - jqr[I2(nmlonp1, i, jmax)] * facmax) /
            (lmin - lmax);
        jqr[a] = jqr[I2(nmlonp1, i, jmin)] + pol * (lat - lmin);
      } else {
        jqr[a] *= fac;
      }
    }
    std::vector<double> smooth(static_cast<std::size_t>(nmlonp1));
    for (int i = 1; i <= nmlonp1; ++i) {
      const double east =
          i == nmlonp1 ? jqr[I2(nmlonp1, 2, j)] : jqr[I2(nmlonp1, i + 1, j)];
      const double west =
          i == 1 ? jqr[I2(nmlonp1, nmlon, j)] : jqr[I2(nmlonp1, i - 1, j)];
      smooth[i - 1] = (east + 3.0 * jqr[I2(nmlonp1, i, j)] + west) / 5.0;
      jqr[I2(nmlonp1, i, j)] = smooth[i - 1];
    }
  }

  ConductanceCurrent out;
  out.jqr = std::move(jqr);
  return out;
}

std::expected<ShellCurrent, std::string> ShellCurrentDensity(
    const ShellCurrentInput& in) {
  const int nmlat = in.nmlat;
  const int nmlon = in.nmlon;
  const int nmlonp1 = nmlon + 1;
  const int nmlath = (nmlat + 1) / 2;
  const int nmlev = in.nmlev;
  if (nmlat < 5 || nmlon < 4 || nmlev < 2) {
    return std::unexpected("壳层电流：网格过小");
  }
  const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * nmlat;
  const std::size_t n3 = n2 * static_cast<std::size_t>(nmlev);
  if (in.jqr.size() != n2 || static_cast<int>(in.ylatm.size()) != nmlat) {
    return std::unexpected("壳层电流：jqr/ylatm 尺寸不符");
  }
  const std::vector<double>* flat[] = {&in.adota1, &in.a1dta2, &in.be3,
                                       &in.sini};
  for (const std::vector<double>* field : flat) {
    if (field->size() != n2) {
      return std::unexpected("壳层电流：二维几何场尺寸应为 (nmlon+1)*nmlat");
    }
  }
  const std::vector<double>* volume[] = {
      &in.ped, &in.hall, &in.adotv1, &in.adotv2, &in.zpot, &in.ed1, &in.ed2};
  for (const std::vector<double>* field : volume) {
    if (field->size() != n3) {
      return std::unexpected("壳层电流：三维场尺寸应为 (nmlon+1)*nmlat*nmlev");
    }
  }
  if (in.current_pg && in.je1pg.size() != n3) {
    return std::unexpected("壳层电流：je1pg 尺寸应为 (nmlon+1)*nmlat*nmlev");
  }

  const double dlonm = 2.0 * kPiDyn / static_cast<double>(nmlon);
  const double length_to_m = in.length_to_m;
  std::vector<double> je1(n3, 0.0), je2(n3, 0.0);
  constexpr double kAdotam = 1.0;
  for (int k = 1; k <= nmlev - 1; ++k) {
    for (int j = 1; j <= nmlat; ++j) {
      for (int i = 1; i <= nmlonp1; ++i) {
        const std::size_t a2 = I2(nmlonp1, i, j);
        const std::size_t a = I3(nmlonp1, nmlev, i, j, k);
        const std::size_t up = I3(nmlonp1, nmlev, i, j, k + 1);
        const double ed1h = 0.5 * (in.ed1[a] + in.ed1[up]);
        const double ed2h = 0.5 * (in.ed2[a] + in.ed2[up]);
        double je =
            in.ped[a] * in.adota1[a2] * (ed1h + in.adotv2[a] * in.be3[a2]);
        je += (in.ped[a] * in.a1dta2[a2] - in.hall[a]) *
              (ed2h - in.adotv1[a] * in.be3[a2]);
        if (in.current_pg) {
          je += 1.0e4 * in.je1pg[a];
        }
        je1[a] = je;
        je2[a] = in.ped[a] * kAdotam * (ed2h - in.adotv1[a] * in.be3[a2]) +
                 (in.ped[a] * in.a1dta2[a2] + in.hall[a]) *
                     (ed1h + in.adotv2[a] * in.be3[a2]);
      }
    }
  }
  // Only je13d gets longitude periodicity (current.F90:747-749); kqphi reads
  // this column.
  for (int k = 1; k <= nmlev; ++k) {
    for (int j = 1; j <= nmlat; ++j) {
      je1[I3(nmlonp1, nmlev, nmlonp1, j, k)] = je1[I3(nmlonp1, nmlev, 1, j, k)];
    }
  }

  std::vector<double> kqphi(n2, 0.0);
  for (int j = 1; j <= nmlat; ++j) {
    const int jdip = j == nmlath ? j - 1 : j;
    const double sinlamq = std::sin(in.ylatm[jdip - 1]);
    const double coslamq2 = 1.0 - sinlamq * sinlamq;
    for (int i = 1; i <= nmlonp1; ++i) {
      const int jfac = j == nmlath ? j - 1 : j;
      const double facsin = sinlamq / in.sini[I2(nmlonp1, i, jfac)];
      const double height0 =
          std::max(in.zpot[I3(nmlonp1, nmlev, i, jfac, 1)], in.h0);
      double fac = std::min(in.r0 / (in.re + height0), 1.0);
      double lamm = std::copysign(std::acos(std::sqrt(coslamq2 * fac)),
                                  in.ylatm[jdip - 1]);
      double sinlamm = std::sin(lamm);
      double sinim = sinlamm / std::sqrt(0.25 + 0.75 * sinlamm * sinlamm);
      double act = std::sqrt(fac) * (sinim / sinlamm * facsin);
      double sum = 0.0;
      for (int k = 1; k <= nmlev - 1; ++k) {
        const double height1 =
            std::max(in.zpot[I3(nmlonp1, nmlev, i, j, k + 1)], in.h0);
        fac = std::min(in.r0 / (in.re + height1), 1.0);
        lamm = std::copysign(std::acos(std::sqrt(coslamq2 * fac)),
                             in.ylatm[j - 1]);
        sinlamm = std::sin(lamm);
        sinim = sinlamm / std::sqrt(0.25 + 0.75 * sinlamm * sinlamm);
        const double actpk = std::sqrt(fac) * (sinim / sinlamm * facsin);
        const double dh =
            (height1 - std::max(in.zpot[I3(nmlonp1, nmlev, i, j, k)], in.h0)) *
            length_to_m;
        sum += 0.5 * (actpk + act) * je1[I3(nmlonp1, nmlev, i, j, k)] * dh;
        act = actpk;
      }
      kqphi[I2(nmlonp1, i, j)] = sum;
    }
  }

  const double half_dlon = 0.5 / dlonm;
  std::vector<double> dkqphi(n2, 0.0);
  for (int j = 1; j <= nmlat; ++j) {
    for (int i = 2; i <= nmlonp1 - 1; ++i) {
      dkqphi[I2(nmlonp1, i, j)] =
          (kqphi[I2(nmlonp1, i + 1, j)] - kqphi[I2(nmlonp1, i - 1, j)]) *
          half_dlon;
    }
    dkqphi[I2(nmlonp1, 1, j)] =
        (kqphi[I2(nmlonp1, 2, j)] - kqphi[I2(nmlonp1, nmlon, j)]) * half_dlon;
    dkqphi[I2(nmlonp1, nmlonp1, j)] = dkqphi[I2(nmlonp1, 1, j)];
  }

  const double r0m = in.r0 * length_to_m;
  std::vector<double> kqlam(n2, 0.0);
  std::vector<double> fsums(static_cast<std::size_t>(nmlat), 0.0);
  std::vector<double> afsums(static_cast<std::size_t>(nmlat), 0.0);
  std::vector<double> fsumn(static_cast<std::size_t>(nmlat), 0.0);
  std::vector<double> afsumn(static_cast<std::size_t>(nmlat), 0.0);
  for (int i = 1; i <= nmlonp1; ++i) {
    std::fill(fsums.begin(), fsums.end(), 0.0);
    std::fill(afsums.begin(), afsums.end(), 0.0);
    std::fill(fsumn.begin(), fsumn.end(), 0.0);
    std::fill(afsumn.begin(), afsumn.end(), 0.0);
    double act = in.jqr[I2(nmlonp1, i, 1)] * r0m * std::cos(in.ylatm[0]) +
                 dkqphi[I2(nmlonp1, i, 1)];
    for (int j = 2; j <= nmlath; ++j) {
      const double difflm = std::fabs(in.ylatm[j - 1] - in.ylatm[j - 2]);
      const double actpk =
          in.jqr[I2(nmlonp1, i, j)] * r0m * std::cos(in.ylatm[j - 1]) +
          dkqphi[I2(nmlonp1, i, j)];
      act += actpk;
      act = -act / 2.0 * difflm;
      fsums[j - 1] = fsums[j - 2] + act;
      afsums[j - 1] = afsums[j - 2] + std::fabs(act);
      act = actpk;
    }
    act = in.jqr[I2(nmlonp1, i, nmlat)] * r0m * std::cos(in.ylatm[nmlat - 1]) +
          dkqphi[I2(nmlonp1, i, nmlat)];
    for (int j = nmlat - 1; j >= nmlath; --j) {
      const double difflm = std::fabs(in.ylatm[j - 1] - in.ylatm[j]);
      const double actpk =
          in.jqr[I2(nmlonp1, i, j)] * r0m * std::cos(in.ylatm[j - 1]) +
          dkqphi[I2(nmlonp1, i, j)];
      act += actpk;
      act = act / 2.0 * difflm;
      fsumn[j - 1] = fsumn[j] + act;
      afsumn[j - 1] = afsumn[j] + std::fabs(act);
      act = actpk;
    }
    for (int j = 1; j <= nmlat; ++j) {
      if (j == 1) {
        kqlam[I2(nmlonp1, i, j)] = -dkqphi[I2(nmlonp1, i, j)];
      }
      if (j == nmlat) {
        kqlam[I2(nmlonp1, i, j)] = dkqphi[I2(nmlonp1, i, j)];
      }
    }
    const double epsn =
        0.5 * (fsums[nmlath - 1] - fsumn[nmlath - 1]) / afsumn[nmlath - 1];
    const double epss =
        0.5 * (fsums[nmlath - 1] - fsumn[nmlath - 1]) / afsums[nmlath - 1];
    for (int j = 2; j <= nmlath; ++j) {
      kqlam[I2(nmlonp1, i, j)] =
          (fsums[j - 1] - epss * afsums[j - 1]) / std::cos(in.ylatm[j - 1]);
    }
    for (int j = nmlath; j <= nmlat - 1; ++j) {
      kqlam[I2(nmlonp1, i, j)] =
          (fsumn[j - 1] + epsn * afsumn[j - 1]) / std::cos(in.ylatm[j - 1]);
    }
  }

  ShellCurrent out;
  out.je1 = std::move(je1);
  out.je2 = std::move(je2);
  out.kqphi = std::move(kqphi);
  out.kqlam = std::move(kqlam);
  return out;
}

std::expected<std::vector<double>, std::string> MageNeutralCurrent(
    const std::vector<double>& rim1, const std::vector<double>& rim2,
    const int nmlon, const int nmlat, const double r0,
    const double length_to_m) {
  if (nmlat < 3 || nmlon < 2) {
    return std::unexpected("MageNeutralCurrent: 网格过小");
  }
  const int nmlonp1 = nmlon + 1;
  const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * nmlat;
  if (rim1.size() != n2 || rim2.size() != n2) {
    return std::unexpected("MageNeutralCurrent: rim 尺寸应为 (nmlon+1)*nmlat");
  }
  const double dfac = r0 * length_to_m;
  if (dfac == 0.0) {
    return std::unexpected("MageNeutralCurrent: r0 换成米之后是 0");
  }
  const double pi = 4.0 * std::atan(1.0);
  const double dlatm = kPiDyn / static_cast<double>(nmlat - 1);
  const double dlonm = 2.0 * kPiDyn / static_cast<double>(nmlon);
  const int nmlath = (nmlat + 1) / 2;
  // cs(0) is the north-pole denominator. j=1 is south pole, j=nmlat is north pole.
  std::vector<double> cs(static_cast<std::size_t>(nmlat + 2));
  for (int j = 0; j <= nmlat + 1; ++j) {
    cs[static_cast<std::size_t>(j)] = std::cos(-pi / 2.0 + (j - 1) * dlatm);
  }
  auto at = [&](const std::vector<double>& field, int i, int j) {
    if (i == 0) {
      i = nmlon;
    } else if (i == nmlonp1 + 1) {
      i = 2;
    }
    return field[I2(nmlonp1, i, j)];
  };
  std::vector<double> nsrhs(n2, 0.0);
  for (int j = 2; j <= nmlat - 1; ++j) {
    if (j == nmlath) {
      continue;
    }
    const double scale = 1.0 / (dlonm * cs[static_cast<std::size_t>(j)]);
    for (int i = 1; i <= nmlonp1; ++i) {
      double diff = 0.0;
      if (i != 1 && i != nmlonp1) {
        diff = 0.5 * (at(rim1, i + 1, j) - at(rim1, i - 1, j));
      } else if (i == 1) {
        diff = 0.5 * (at(rim1, 2, j) - at(rim1, 0, j));
      } else {
        diff = 0.5 * (at(rim1, 1, j) - at(rim1, nmlonp1 - 1, j));
      }
      nsrhs[I2(nmlonp1, i, j)] = scale * diff;
    }
  }
  for (int j = 1; j <= nmlat; ++j) {
    if (j == 1) {
      const double fac = -2.0 / static_cast<double>(nmlon) *
                         RowSum(rim2, nmlonp1, 2, nmlon) /
                         cs[static_cast<std::size_t>(2)];
      for (int i = 1; i <= nmlonp1; ++i) {
        nsrhs[I2(nmlonp1, i, 1)] = fac;
      }
    } else if (j == nmlat) {
      const double fac = -2.0 / static_cast<double>(nmlon) *
                         RowSum(rim2, nmlonp1, nmlat - 1, nmlon) / cs[0];
      for (int i = 1; i <= nmlonp1; ++i) {
        nsrhs[I2(nmlonp1, i, nmlat)] = fac;
      }
    } else if (j == nmlath) {
      const double c0 = cs[static_cast<std::size_t>(j)];
      const double c1 = cs[static_cast<std::size_t>(j + 1)];
      for (int i = 1; i <= nmlonp1; ++i) {
        const int ip = (i == nmlonp1) ? nmlonp1 + 1 : i + 1;
        nsrhs[I2(nmlonp1, i, j)] =
            0.5 / dlonm * (at(rim1, ip, j) - at(rim1, i - 1, j)) +
            1.0 / dlatm * (c0 * at(rim2, i, j) + c1 * at(rim2, i, j + 1));
      }
    } else if (j < nmlath) {
      const double scale =
          1.0 / (dlatm * cs[static_cast<std::size_t>(j)]) * 0.5;
      const double c_hi = cs[static_cast<std::size_t>(j + 1)];
      const double c_lo = cs[static_cast<std::size_t>(j - 1)];
      for (int i = 1; i <= nmlonp1; ++i) {
        nsrhs[I2(nmlonp1, i, j)] -=
            scale * (at(rim2, i, j + 1) * c_hi - at(rim2, i, j - 1) * c_lo);
      }
    } else {
      const double scale =
          1.0 / (dlatm * cs[static_cast<std::size_t>(j)]) * 0.5;
      const double c_hi = cs[static_cast<std::size_t>(j + 1)];
      const double c_lo = cs[static_cast<std::size_t>(j - 1)];
      for (int i = 1; i <= nmlonp1; ++i) {
        nsrhs[I2(nmlonp1, i, j)] +=
            scale * (at(rim2, i, j + 1) * c_hi - at(rim2, i, j - 1) * c_lo);
      }
    }
  }
  for (int j = 1; j <= nmlat; ++j) {
    nsrhs[I2(nmlonp1, nmlonp1, j)] = nsrhs[I2(nmlonp1, 1, j)];
  }
  for (double& value : nsrhs) {
    value = -value / dfac;
  }
  return nsrhs;
}

}  // namespace tiegcm
