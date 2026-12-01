#include "interp.h"

namespace tiegcm {
namespace {

// find from interp.F90:94-126: returns i with xp(i) <= value < xp(i+1), or 0 / nxp if out of bounds.
int FindBracket(const std::vector<double>& x, double value) {
  const int n = static_cast<int>(x.size());
  if (value < x[0]) {
    return 0;
  }
  if (value >= x[static_cast<std::size_t>(n - 1)]) {
    return n;
  }
  int left = 1;
  int right = n;
  while (left + 1 < right) {
    const int mid = (left + right) / 2;
    if (x[static_cast<std::size_t>(mid - 1)] <= value) {
      left = mid;
    } else {
      right = mid;
    }
  }
  return (left + right) / 2;
}

}  // namespace

std::vector<double> Interp1d(const std::vector<double>& x,
                             const std::vector<double>& xp,
                             const std::vector<double>& fp) {
  const int nx = static_cast<int>(x.size());
  const int nxp = static_cast<int>(xp.size());
  std::vector<double> out(static_cast<std::size_t>(nx));
  for (int i = 0; i < nx; ++i) {
    int i0 = FindBracket(xp, x[static_cast<std::size_t>(i)]);
    int i1 = i0 + 1;
    if (i0 <= 0) {
      i0 = 1;
      i1 = 2;
    }
    if (i1 >= nxp + 1) {
      i0 = nxp - 1;
      i1 = nxp;
    }
    const double x0 = xp[static_cast<std::size_t>(i0 - 1)];
    const double x1 = xp[static_cast<std::size_t>(i1 - 1)];
    const double f0 = fp[static_cast<std::size_t>(i0 - 1)];
    const double f1 = fp[static_cast<std::size_t>(i1 - 1)];
    const double location = x[static_cast<std::size_t>(i)];
    out[static_cast<std::size_t>(i)] =
        ((x1 - location) * f0 + (location - x0) * f1) / (x1 - x0);
  }
  return out;
}

std::vector<double> Interp2d(const std::vector<double>& x,
                             const std::vector<double>& y,
                             const std::vector<double>& xp,
                             const std::vector<double>& yp,
                             const std::vector<double>& fp) {
  const std::size_t nxp = xp.size();
  const std::size_t nyp = yp.size();
  const std::size_t nx = x.size();
  const std::size_t ny = y.size();
  std::vector<double> aux(nxp * ny);
  for (std::size_t i = 0; i < nxp; ++i) {
    std::vector<double> column(nyp);
    for (std::size_t j = 0; j < nyp; ++j) {
      column[j] = fp[i + nxp * j];
    }
    const std::vector<double> along = Interp1d(y, yp, column);
    for (std::size_t j = 0; j < ny; ++j) {
      aux[i + nxp * j] = along[j];
    }
  }
  std::vector<double> out(nx * ny);
  for (std::size_t j = 0; j < ny; ++j) {
    std::vector<double> row(nxp);
    for (std::size_t i = 0; i < nxp; ++i) {
      row[i] = aux[i + nxp * j];
    }
    const std::vector<double> along = Interp1d(x, xp, row);
    for (std::size_t i = 0; i < nx; ++i) {
      out[i + nx * j] = along[i];
    }
  }
  return out;
}

}  // namespace tiegcm
