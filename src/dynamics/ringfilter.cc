#include "ringfilter.h"

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "filter.h"

namespace tiegcm {
namespace {

// Slots within a level. All work arrays are laid out as
// (lon or chunk_id or order, level) with level-fastest, matching Fortran's
// `dimension(nlon,lev0:lev1)`.
struct Levels {
  int lev0;
  int nlev;

  [[nodiscard]] std::size_t operator()(int k) const {
    return static_cast<std::size_t>(k - lev0);
  }
  [[nodiscard]] std::size_t Pair(int outer, int k) const {
    return static_cast<std::size_t>(outer - 1) *
               static_cast<std::size_t>(nlev) +
           (*this)(k);
  }
};

// Workspace reused across latitudes: RingFilterAllLatitudes allocates once per
// latitude band, and trig tables are built once (depending only on i, m, and
// dlamda). Reuse does not alter expression evaluation order, so results are
// bit-identical to the original implementation.
struct Scratch {
  std::vector<double> cos_tab;
  std::vector<double> sin_tab;
  std::vector<double> a0;
  std::vector<double> a;
  std::vector<double> b;
  std::vector<double> wm;
  std::vector<double> fx;
  std::vector<double> avg;
  std::vector<double> left;
  std::vector<double> right;
  int nlon = 0;
  int order = 0;
  bool trig_ready = false;
};

void BuildTrig(const Grid& grid, const DerivedConstants& constants,
               const int order, Scratch* s) {
  const int nlon = grid.Nlon();
  if (s->trig_ready && s->nlon == nlon && s->order == order) {
    return;
  }
  s->nlon = nlon;
  s->order = order;
  s->cos_tab.assign(static_cast<std::size_t>(order) * nlon, 0.0);
  s->sin_tab.assign(static_cast<std::size_t>(order) * nlon, 0.0);
  const double dlamda = constants.Dlamda();
  for (int i = 1; i <= nlon; ++i) {
    const double ang = i * dlamda;
    for (int m = 1; m <= order; ++m) {
      const double m_ang = m * ang;
      const std::size_t at = static_cast<std::size_t>(m - 1) * nlon + (i - 1);
      s->cos_tab[at] = std::cos(m_ang);
      s->sin_tab[at] = std::sin(m_ang);
    }
  }
  s->trig_ready = true;
}

void RingFilterSliceImpl(const DerivedConstants& constants, const Grid& grid,
                         double* __restrict__ slice,
                         const std::size_t col_stride, const int lev0,
                         const int lev1, const int lat, const int order,
                         const RingFilterKind kind, Scratch* s) {
  const int nchnk = constants.FilterChunks(lat);
  if (nchnk == 0) {
    return;
  }
  const int nlon = grid.Nlon();
  const Levels lv{lev0, lev1 - lev0 + 1};
  const std::size_t nk = static_cast<std::size_t>(lv.nlev);
  const double inv_nlon = 1.0 / nlon;
  BuildTrig(grid, constants, order, s);

  s->a0.assign(nk, 0.0);
  s->a.assign(static_cast<std::size_t>(order) * nk, 0.0);
  s->b.assign(static_cast<std::size_t>(order) * nk, 0.0);
  s->wm.resize(static_cast<std::size_t>(nlon) * nk);
  s->fx.resize(static_cast<std::size_t>(nlon) * nk);

  double* __restrict__ pa0 = s->a0.data();
  double* __restrict__ pa = s->a.data();
  double* __restrict__ pb = s->b.data();
  const double* __restrict__ pc = s->cos_tab.data();
  const double* __restrict__ ps = s->sin_tab.data();

  if (order == 3) {
    double* __restrict__ pa1 = pa;
    double* __restrict__ pa2 = pa + nk;
    double* __restrict__ pa3 = pa + 2 * nk;
    double* __restrict__ pb1 = pb;
    double* __restrict__ pb2 = pb + nk;
    double* __restrict__ pb3 = pb + 2 * nk;
    const double* __restrict__ pc1 = pc;
    const double* __restrict__ pc2 = pc + nlon;
    const double* __restrict__ pc3 = pc + 2 * nlon;
    const double* __restrict__ ps1 = ps;
    const double* __restrict__ ps2 = ps + nlon;
    const double* __restrict__ ps3 = ps + 2 * nlon;
    for (int i = 0; i < nlon; ++i) {
      const double* __restrict__ fp =
          slice + static_cast<std::size_t>(i + 2) * col_stride;
      const double c1 = pc1[i], c2 = pc2[i], c3 = pc3[i];
      const double s1 = ps1[i], s2 = ps2[i], s3 = ps3[i];
#pragma GCC ivdep
      for (std::size_t n = 0; n < nk; ++n) {
        const double v = fp[n];
        pa0[n] += v;
        pa1[n] += v * c1;
        pb1[n] += v * s1;
        pa2[n] += v * c2;
        pb2[n] += v * s2;
        pa3[n] += v * c3;
        pb3[n] += v * s3;
      }
    }
  } else if (order == 1) {
    for (int i = 0; i < nlon; ++i) {
      const double* __restrict__ fp =
          slice + static_cast<std::size_t>(i + 2) * col_stride;
      const double c1 = pc[i], s1 = ps[i];
#pragma GCC ivdep
      for (std::size_t n = 0; n < nk; ++n) {
        const double v = fp[n];
        pa0[n] += v;
        pa[n] += v * c1;
        pb[n] += v * s1;
      }
    }
  } else {
    for (int i = 1; i <= nlon; ++i) {
      const double* __restrict__ fp =
          slice + static_cast<std::size_t>(i + 1) * col_stride;
#pragma GCC ivdep
      for (std::size_t n = 0; n < nk; ++n) {
        const double v = fp[n];
        pa0[n] += v;
        for (int m = 1; m <= order; ++m) {
          const std::size_t ms = static_cast<std::size_t>(m - 1) * nk + n;
          const std::size_t at =
              static_cast<std::size_t>(m - 1) * nlon + (i - 1);
          pa[ms] += v * pc[at];
          pb[ms] += v * ps[at];
        }
      }
    }
  }
  for (std::size_t m = 0; m < nk; ++m) {
    pa0[m] *= inv_nlon;
  }
  const double two_inv_nlon = 2.0 * inv_nlon;
  for (std::size_t m = 0; m < s->a.size(); ++m) {
    pa[m] *= two_inv_nlon;
    pb[m] *= two_inv_nlon;
  }

  double* __restrict__ pwm = s->wm.data();
  double* __restrict__ pfx = s->fx.data();
  if (order == 3) {
    const double* __restrict__ pa1 = pa;
    const double* __restrict__ pa2 = pa + nk;
    const double* __restrict__ pa3 = pa + 2 * nk;
    const double* __restrict__ pb1 = pb;
    const double* __restrict__ pb2 = pb + nk;
    const double* __restrict__ pb3 = pb + 2 * nk;
    const double* __restrict__ pc1 = pc;
    const double* __restrict__ pc2 = pc + nlon;
    const double* __restrict__ pc3 = pc + 2 * nlon;
    const double* __restrict__ ps1 = ps;
    const double* __restrict__ ps2 = ps + nlon;
    const double* __restrict__ ps3 = ps + 2 * nlon;
    for (int i = 0; i < nlon; ++i) {
      const double* __restrict__ fp =
          slice + static_cast<std::size_t>(i + 2) * col_stride;
      const std::size_t base = static_cast<std::size_t>(i) * nk;
      double* __restrict__ wm_i = pwm + base;
      double* __restrict__ fx_i = pfx + base;
      const double c1 = pc1[i], c2 = pc2[i], c3 = pc3[i];
      const double s1 = ps1[i], s2 = ps2[i], s3 = ps3[i];
#pragma GCC ivdep
      for (std::size_t n = 0; n < nk; ++n) {
        double value = pa0[n];
        value += pa1[n] * c1 + pb1[n] * s1;
        value += pa2[n] * c2 + pb2[n] * s2;
        value += pa3[n] * c3 + pb3[n] * s3;
        wm_i[n] = value;
        fx_i[n] = fp[n] - value;
      }
    }
  } else if (order == 1) {
    for (int i = 0; i < nlon; ++i) {
      const double* __restrict__ fp =
          slice + static_cast<std::size_t>(i + 2) * col_stride;
      const std::size_t base = static_cast<std::size_t>(i) * nk;
      double* __restrict__ wm_i = pwm + base;
      double* __restrict__ fx_i = pfx + base;
      const double c1 = pc[i], s1 = ps[i];
#pragma GCC ivdep
      for (std::size_t n = 0; n < nk; ++n) {
        const double value = pa0[n] + pa[n] * c1 + pb[n] * s1;
        wm_i[n] = value;
        fx_i[n] = fp[n] - value;
      }
    }
  } else {
    for (int i = 1; i <= nlon; ++i) {
      const double* __restrict__ fp =
          slice + static_cast<std::size_t>(i + 1) * col_stride;
      const std::size_t base = static_cast<std::size_t>(i - 1) * nk;
      double* __restrict__ wm_i = pwm + base;
      double* __restrict__ fx_i = pfx + base;
#pragma GCC ivdep
      for (std::size_t n = 0; n < nk; ++n) {
        double value = pa0[n];
        for (int m = 1; m <= order; ++m) {
          const std::size_t ms = static_cast<std::size_t>(m - 1) * nk + n;
          const std::size_t at =
              static_cast<std::size_t>(m - 1) * nlon + (i - 1);
          value += pa[ms] * pc[at] + pb[ms] * ps[at];
        }
        wm_i[n] = value;
        fx_i[n] = fp[n] - value;
      }
    }
  }

  const int n = nlon / nchnk;
  const double inv_n = 1.0 / n;
  s->avg.assign(static_cast<std::size_t>(nchnk) * nk, 0.0);
  {
    double* __restrict__ pavg = s->avg.data();
    for (int ichnk = 0; ichnk < nchnk; ++ichnk) {
      double* __restrict__ a_col = pavg + static_cast<std::size_t>(ichnk) * nk;
      for (int m = 0; m < n; ++m) {
        const double* __restrict__ fx_m =
            pfx + static_cast<std::size_t>(ichnk * n + m) * nk;
#pragma GCC ivdep
        for (std::size_t kk = 0; kk < nk; ++kk) {
          a_col[kk] += fx_m[kk];
        }
      }
#pragma GCC ivdep
      for (std::size_t kk = 0; kk < nk; ++kk) {
        a_col[kk] *= inv_n;
      }
    }
  }

  s->left.resize(nk);
  s->right.resize(nk);
  const bool oplus = (kind == RingFilterKind::kOplus);
  for (int ichnk = 1; ichnk <= nchnk; ++ichnk) {
    const auto wrap = [nchnk](int c) {
      while (c <= 0) {
        c += nchnk;
      }
      while (c >= nchnk + 1) {
        c -= nchnk;
      }
      return c;
    };
    const int im2 = wrap(ichnk - 2);
    const int im1 = wrap(ichnk - 1);
    const int ip1 = wrap(ichnk + 1);
    const int ip2 = wrap(ichnk + 2);
    const double* __restrict__ pim2 =
        s->avg.data() + static_cast<std::size_t>(im2 - 1) * nk;
    const double* __restrict__ pim1 =
        s->avg.data() + static_cast<std::size_t>(im1 - 1) * nk;
    const double* __restrict__ pself =
        s->avg.data() + static_cast<std::size_t>(ichnk - 1) * nk;
    const double* __restrict__ pip1 =
        s->avg.data() + static_cast<std::size_t>(ip1 - 1) * nk;
    const double* __restrict__ pip2 =
        s->avg.data() + static_cast<std::size_t>(ip2 - 1) * nk;
    double* __restrict__ pl = s->left.data();
    double* __restrict__ pr = s->right.data();
#pragma GCC ivdep
    for (std::size_t kk = 0; kk < nk; ++kk) {
      const double c_im2 = pim2[kk];
      const double c_im1 = pim1[kk];
      const double c_self = pself[kk];
      const double c_ip1 = pip1[kk];
      const double c_ip2 = pip2[kk];
      pl[kk] = (-c_im2 + 7.0 * c_im1 + 7.0 * c_self - c_ip1) / 12.0;
      pr[kk] = (-c_im1 + 7.0 * c_self + 7.0 * c_ip1 - c_ip2) / 12.0;
    }
    for (int m = 1; m <= n; ++m) {
      const int col_idx = (ichnk - 1) * n + (m - 1);
      const double* __restrict__ wm_i =
          pwm + static_cast<std::size_t>(col_idx) * nk;
      double* __restrict__ pd =
          slice + static_cast<std::size_t>(col_idx + 2) * col_stride;
      if (oplus) {
        const double quad = 3.0 * m * m - 3.0 * m + 1.0;
        const double lin = 2.0 * m - 1.0;
#pragma GCC ivdep
        for (std::size_t nn = 0; nn < nk; ++nn) {
          const double c_self = pself[nn];
          const double l = pl[nn];
          const double r = pr[nn];
          const double fa = (l + r - 2.0 * c_self) * inv_n * inv_n;
          const double fb = (3.0 * c_self - 2.0 * l - r) * inv_n;
          pd[nn] = (fa * quad + fb * lin + l) + wm_i[nn];
        }
      } else {
        const double w_left = static_cast<double>(n - m) * inv_n;
        const double w_right = static_cast<double>(m) * inv_n;
#pragma GCC ivdep
        for (std::size_t nn = 0; nn < nk; ++nn) {
          pd[nn] = (pl[nn] * w_left + pr[nn] * w_right) + wm_i[nn];
        }
      }
    }
  }
  // Four periodic columns (ringfilter.F:154-156).
  double* __restrict__ p0 = slice;
  double* __restrict__ p1 = slice + col_stride;
  double* __restrict__ pe0 =
      slice + static_cast<std::size_t>(nlon + 2) * col_stride;
  double* __restrict__ pe1 =
      slice + static_cast<std::size_t>(nlon + 3) * col_stride;
  const double* __restrict__ src_m1 =
      slice + static_cast<std::size_t>(nlon) * col_stride;
  const double* __restrict__ src_n =
      slice + static_cast<std::size_t>(nlon + 1) * col_stride;
  const double* __restrict__ src_1 = slice + 2 * col_stride;
  const double* __restrict__ src_2 = slice + 3 * col_stride;
  for (std::size_t n = 0; n < nk; ++n) {
    p0[n] = src_m1[n];
    p1[n] = src_n[n];
    pe0[n] = src_1[n];
    pe1[n] = src_2[n];
  }
}

}  // namespace

void RingFilter(const DerivedConstants& constants, const Grid& grid,
                Field<3>* f, const int lev0, const int lev1, const int lat,
                const int order, const RingFilterKind kind) {
  Scratch scratch;
  RingFilterSliceImpl(constants, grid, &(*f)(lev0, 1, lat), f->Extent()[0],
                      lev0, lev1, lat, order, kind, &scratch);
}

void RingFilterSlice(const DerivedConstants& constants, const Grid& grid,
                     double* slice, const int lev0, const int lev1,
                     const int lat, const int order,
                     const RingFilterKind kind) {
  static thread_local Scratch s1, s3, s_other;
  Scratch* sp = (order == 1) ? &s1 : ((order == 3) ? &s3 : &s_other);
  const std::size_t nk = static_cast<std::size_t>(lev1 - lev0 + 1);
  RingFilterSliceImpl(constants, grid, slice, nk, lev0, lev1, lat, order, kind,
                      sp);
}

void RingFilterAllLatitudes(const DerivedConstants& constants, const Grid& grid,
                            Field<3>* f, int lev0, int lev1, int lat0, int lat1,
                            int order, RingFilterKind kind) {
  static thread_local Scratch s1, s3, s_other;
  Scratch* sp = (order == 1) ? &s1 : ((order == 3) ? &s3 : &s_other);
  const std::size_t col_stride = f->Extent()[0];
  for (int j = lat0; j <= lat1; ++j) {
    RingFilterSliceImpl(constants, grid, &(*f)(lev0, 1, j), col_stride, lev0,
                        lev1, j, order, kind, sp);
  }
}

}  // namespace tiegcm
