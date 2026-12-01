#include "tridiagonal.h"

#include <cstddef>
#include <vector>

namespace tiegcm {

void SolveTridiagonal(std::span<const double> a, std::span<const double> b,
                      std::span<const double> c, std::span<const double> f,
                      std::span<double> x, int lev0, int lev1, int k1, int k2,
                      int lon0, int lon1, int lon_max) {
  const int nlev = lev1 - lev0 + 1;
  const int nlon = lon1 - lon0 + 1;
  const int lon_begin = lon0 == 1 ? 3 : lon0;
  const int lon_end = lon1 == lon_max ? lon1 - 2 : lon1;
  if (lon_begin > lon_end || k1 > k2) {
    return;
  }
  static thread_local std::vector<double> w2;
  const std::size_t buf_size =
      static_cast<std::size_t>(nlev) * static_cast<std::size_t>(nlon);
  w2.resize(buf_size);

  const double* __restrict__ pa = a.data();
  const double* __restrict__ pb = b.data();
  const double* __restrict__ pc = c.data();
  const double* __restrict__ pf = f.data();
  double* __restrict__ px = x.data();
  double* __restrict__ pw2 = w2.data();

  const int ncols = lon_end - lon_begin + 1;
  const int blocked_end = lon_begin + (ncols / 4) * 4;
  const std::size_t k0_off = static_cast<std::size_t>(k1 - lev0);

  // Fused forward elimination and forward substitution: keep w1 in registers and write w3 directly into x,
  // eliminating two buffers (w1/w3) and one pass. Arithmetic order matches the original three-pass loop verbatim
  // (c[prev]/w1[prev], b[cur]-a[cur]*w2[prev], (f[cur]-a[cur]*w3[prev])/w1[cur], w3[cur]-w2[cur]*x[above])
  // for bit-exact results.
  for (int ib = lon_begin; ib < blocked_end; ib += 4) {
    const std::size_t base0 =
        static_cast<std::size_t>(ib - lon0) * static_cast<std::size_t>(nlev);
    const std::size_t base1 = base0 + static_cast<std::size_t>(nlev);
    const std::size_t base2 = base1 + static_cast<std::size_t>(nlev);
    const std::size_t base3 = base2 + static_cast<std::size_t>(nlev);

    double w1_0 = pb[base0], w1_1 = pb[base1], w1_2 = pb[base2],
           w1_3 = pb[base3];
    double w3_0 = 0.0, w3_1 = 0.0, w3_2 = 0.0, w3_3 = 0.0;
    if (k1 == lev0) {
      w3_0 = pf[base0] / w1_0;
      w3_1 = pf[base1] / w1_1;
      w3_2 = pf[base2] / w1_2;
      w3_3 = pf[base3] / w1_3;
      px[base0] = w3_0;
      px[base1] = w3_1;
      px[base2] = w3_2;
      px[base3] = w3_3;
    }
    for (int k = k1 + 1; k <= k2; ++k) {
      const std::size_t prev = static_cast<std::size_t>(k - 1 - lev0);
      const std::size_t cur = static_cast<std::size_t>(k - lev0);

      const double c2_0 = pc[base0 + prev] / w1_0;
      const double c2_1 = pc[base1 + prev] / w1_1;
      const double c2_2 = pc[base2 + prev] / w1_2;
      const double c2_3 = pc[base3 + prev] / w1_3;
      pw2[base0 + prev] = c2_0;
      pw2[base1 + prev] = c2_1;
      pw2[base2 + prev] = c2_2;
      pw2[base3 + prev] = c2_3;

      w1_0 = pb[base0 + cur] - pa[base0 + cur] * c2_0;
      w1_1 = pb[base1 + cur] - pa[base1 + cur] * c2_1;
      w1_2 = pb[base2 + cur] - pa[base2 + cur] * c2_2;
      w1_3 = pb[base3 + cur] - pa[base3 + cur] * c2_3;

      if (k - 1 == k1 && k1 != lev0) {
        w3_0 = pf[base0 + k0_off] / (pb[base0 + k0_off]);
        w3_1 = pf[base1 + k0_off] / (pb[base1 + k0_off]);
        w3_2 = pf[base2 + k0_off] / (pb[base2 + k0_off]);
        w3_3 = pf[base3 + k0_off] / (pb[base3 + k0_off]);
        px[base0 + k0_off] = w3_0;
        px[base1 + k0_off] = w3_1;
        px[base2 + k0_off] = w3_2;
        px[base3 + k0_off] = w3_3;
      }

      w3_0 = (pf[base0 + cur] - pa[base0 + cur] * w3_0) / w1_0;
      w3_1 = (pf[base1 + cur] - pa[base1 + cur] * w3_1) / w1_1;
      w3_2 = (pf[base2 + cur] - pa[base2 + cur] * w3_2) / w1_2;
      w3_3 = (pf[base3 + cur] - pa[base3 + cur] * w3_3) / w1_3;
      px[base0 + cur] = w3_0;
      px[base1 + cur] = w3_1;
      px[base2 + cur] = w3_2;
      px[base3 + cur] = w3_3;
    }
    if (k1 == k2) {
      px[base0 + k0_off] = pf[base0 + k0_off] / w1_0;
      px[base1 + k0_off] = pf[base1 + k0_off] / w1_1;
      px[base2 + k0_off] = pf[base2 + k0_off] / w1_2;
      px[base3 + k0_off] = pf[base3 + k0_off] / w1_3;
    }
    double x0 = w3_0, x1 = w3_1, x2 = w3_2, x3 = w3_3;
    for (int k = k2 - 1; k >= k1; --k) {
      const std::size_t cur = static_cast<std::size_t>(k - lev0);
      x0 = px[base0 + cur] - pw2[base0 + cur] * x0;
      x1 = px[base1 + cur] - pw2[base1 + cur] * x1;
      x2 = px[base2 + cur] - pw2[base2 + cur] * x2;
      x3 = px[base3 + cur] - pw2[base3 + cur] * x3;
      px[base0 + cur] = x0;
      px[base1 + cur] = x1;
      px[base2 + cur] = x2;
      px[base3 + cur] = x3;
    }
  }

  for (int i = blocked_end; i <= lon_end; ++i) {
    const std::size_t base =
        static_cast<std::size_t>(i - lon0) * static_cast<std::size_t>(nlev);
    double w1_prev = pb[base];
    double w3_prev = 0.0;
    if (k1 == lev0) {
      w3_prev = pf[base] / w1_prev;
      px[base] = w3_prev;
    }
    for (int k = k1 + 1; k <= k2; ++k) {
      const std::size_t prev = static_cast<std::size_t>(k - 1 - lev0);
      const std::size_t cur = static_cast<std::size_t>(k - lev0);
      const double c2 = pc[base + prev] / w1_prev;
      pw2[base + prev] = c2;
      w1_prev = pb[base + cur] - pa[base + cur] * c2;
      if (k - 1 == k1 && k1 != lev0) {
        w3_prev = pf[base + k0_off] / pb[base + k0_off];
        px[base + k0_off] = w3_prev;
      }
      w3_prev = (pf[base + cur] - pa[base + cur] * w3_prev) / w1_prev;
      px[base + cur] = w3_prev;
    }
    if (k1 == k2) {
      w3_prev = pf[base + k0_off] / w1_prev;
      px[base + k0_off] = w3_prev;
    }
    double x_abv = w3_prev;
    for (int k = k2 - 1; k >= k1; --k) {
      const std::size_t cur = static_cast<std::size_t>(k - lev0);
      x_abv = px[base + cur] - pw2[base + cur] * x_abv;
      px[base + cur] = x_abv;
    }
  }
}

}  // namespace tiegcm
