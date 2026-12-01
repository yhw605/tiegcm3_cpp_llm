#include "dynamo_coefficients.h"

#include <algorithm>
#include <cmath>

namespace tiegcm {
namespace {

constexpr double kPiDyn = 3.14159265358979312;  // cons.F pi_dyn

// Periodic longitude column mapping (1-based i -> 0-based column of zigm_glb). htrpex copies
// i=1..nmlon0 directly, then periodically extends wkarray(0)=wkarray(nmlon0-1), wkarray(nmlon0+1)=wkarray(2).
// The 9-point stencil only accesses i-1..i+1 (i=1..nmlon0), i.e. 0..nmlon0+1.
inline int Col0(int i, int nmlon0) {
  if (i == 0)
    return nmlon0 -
           2;  // wkarray(0) <- wkarray(nmlon0-1) (1-based) = 0-based nmlon0-2
  if (i == nmlon0 + 1)
    return 1;  // wkarray(nmlon0+1) <- wkarray(2) (1-based) = 0-based 1
  return i - 1;
}

}  // namespace

std::vector<double> Colath(const MagneticGrid& grid, const double sunlon_rad,
                           const AuroralOvalParams& oval) {
  const int nmlat = grid.nmlat;
  const int nmlon = grid.nmlon;
  const int nmlonp1 = nmlon + 1;
  const int nmlat0 = (nmlat + 1) / 2;

  const double pi = 4.0 * std::atan(1.0);
  const double rtd = 180.0 / pi;
  const double dtr = pi / 180.0;

  // Non-GAMERA (colath.F:54-59): unconditionally overwrites crit(1:2) after
  // aurora_cons (even when iamie > 0): crit1 = clamp(0.5*(theta0_n+theta0_s)*rtd+5, 15, 30).
  // GAMERA (colath.F:32-43) uses auroral colatitude: crit1=max(aurllb+5,15), crit2=crit1+10.
  double crit1 = 0.0;
  double crit2 = 0.0;
  if (oval.gamera_crit) {
    const double crit1deg = std::max(oval.aurllb_n_deg, oval.aurllb_s_deg);
    crit1 = std::max(crit1deg + 5.0, 15.0) * dtr;
    crit2 = crit1 + 10.0 * dtr;
  } else {
    double crit1deg =
        std::max(15.0, 0.5 * (oval.theta0_n + oval.theta0_s) * rtd + 5.0);
    crit1deg = std::min(30.0, crit1deg);
    crit1 = crit1deg * dtr;
    crit2 = crit1 + 15.0 * dtr;
  }

  const double ofdc =
      std::sqrt(std::pow(0.5 * (oval.offc_n + oval.offc_s), 2) +
                std::pow(0.5 * (oval.dskofc_n + oval.dskofc_s), 2));
  const double cosofc = std::cos(ofdc);
  const double sinofc = std::sin(ofdc);
  const double aslonc = std::asin(0.5 * (oval.dskofc_n + oval.dskofc_s) / ofdc);

  std::vector<double> pfrac(static_cast<std::size_t>(nmlonp1) * nmlat0, 0.0);
  for (int j = 1; j <= nmlat0; ++j) {
    const double ylat =
        grid.ylatm[static_cast<std::size_t>(j - 1 + nmlat0 - 1)];
    const double sinlat = std::sin(std::fabs(ylat));
    const double coslat = std::cos(ylat);
    for (int i = 1; i <= nmlonp1; ++i) {
      const double x = std::cos(grid.ylonm[i - 1] - sunlon_rad + aslonc);
      const double colatc = std::acos(cosofc * sinlat - sinofc * coslat * x);
      double pf = (colatc - crit1) / (crit2 - crit1);
      pf = std::clamp(pf, 0.0, 1.0);
      pfrac[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)] = pf;
    }
  }
  return pfrac;
}

std::expected<DynamoCoeffOutput, std::string> AssembleDynamoCoefficients(
    const MagneticGrid& grid, const DynamoCoeffInput& in,
    const double sunlon_rad, const AuroralOvalParams& oval) {
  const int nmlat = grid.nmlat;
  const int nmlon = grid.nmlon;
  const int nmlon0 = nmlon + 1;
  const int nmlonp1 = nmlon + 1;
  const int nmlat0 = (nmlat + 1) / 2;
  const int nmlath = (nmlat + 1) / 2;

  const std::size_t nfull = static_cast<std::size_t>(nmlonp1) * nmlat;
  for (const auto* v : {&in.zigm11_glb, &in.zigm22_glb, &in.zigmc_glb,
                        &in.zigm2_glb, &in.rhs_glb, &in.phihm}) {
    if (v->size() != nfull) {
      return std::unexpected("AssembleDynamoCoefficients: 输入场尺寸应为 " +
                             std::to_string(nfull));
    }
  }

  const double pi = 4.0 * std::atan(1.0);
  const double dtr = pi / 180.0;
  const double dlatm = kPiDyn / (nmlat - 1);
  const double dlonm = 2.0 * kPiDyn / nmlon;

  // Mutable copies of global fields (modified in-place during preprocessing). Row-major [(jj)*nmlonp1 + (i-1)], 1-based jj.
  std::vector<double> z11 = in.zigm11_glb;
  std::vector<double> z22 = in.zigm22_glb;
  std::vector<double> zc = in.zigmc_glb;
  std::vector<double> z2 = in.zigm2_glb;

  // cs(j) 1-based j=1..nmlat0 (stencils:3014-3016).
  std::vector<double> cs(nmlat0);
  for (int j = 1; j <= nmlat0; ++j) {
    cs[j - 1] = std::cos(kPiDyn / 2.0 - (nmlat0 - j) * dlatm);
  }

  auto Z = [&](const std::vector<double>& v, int i, int jj) -> double& {
    return const_cast<double&>(
        v[static_cast<std::size_t>(jj - 1) * nmlonp1 + (i - 1)]);
  };

  // zigm preprocessing (stencils:3021-3062): scale northern hemisphere rows jj, fold/mirror southern hemisphere rows jjj.
  const int j0off = nmlat0 - nmlath;  // = 0
  for (int j = 1; j <= nmlath; ++j) {
    const int jj = nmlath + j - 1;   // 1-based north: 49..97
    const int jjj = nmlath - j + 1;  // 1-based south: 49..1
    const double csj = cs[j0off + j - 1];
    for (int i = 1; i <= nmlonp1; ++i) {
      const double zc_old = Z(zc, i, jj);
      const double z2_old = Z(z2, i, jj);
      const double zc_new = (zc_old + z2_old) / (4.0 * dlatm * dlonm);
      const double z2_new = zc_new - 2.0 * z2_old / (4.0 * dlatm * dlonm);
      Z(zc, i, jj) = zc_new;
      Z(z2, i, jj) = z2_new;
      Z(z22, i, jj) = Z(z22, i, jj) * csj / (dlatm * dlatm);
      Z(zc, i, jjj) = -zc_new;
      Z(z2, i, jjj) = -z2_new;
      Z(z22, i, jjj) = Z(z22, i, jj);
      if (j != nmlath) {
        const double z11_new = Z(z11, i, jj) / (csj * dlonm * dlonm);
        Z(z11, i, jj) = z11_new;
        Z(z11, i, jjj) = z11_new;
      }
    }
  }
  for (int i = 1; i <= nmlonp1; ++i) {
    Z(z11, i, 1) = 0.0;
    Z(z11, i, nmlat) = 0.0;
  }

  // c (modified stencil, 10 slots) and cofum (unmodified, 9 slots), both on finest grid nmlon0 x nmlat0.
  std::vector<double> c(static_cast<std::size_t>(nmlon0) * nmlat0 * 10, 0.0);
  std::vector<double> cofum(static_cast<std::size_t>(nmlon0) * nmlat0 * 9, 0.0);
  auto C = [&](int i, int j, int n) -> double& {
    return c[(static_cast<std::size_t>(j - 1) * nmlon0 + (i - 1)) * 10 +
             (n - 1)];
  };
  auto CF = [&](int i, int j, int n) -> double& {
    return cofum[(static_cast<std::size_t>(j - 1) * nmlon0 + (i - 1)) * 9 +
                 (n - 1)];
  };

  // htrpex's wkarray(i,j)=sym*coeff(i,nmlat0-j+1), coeff=zigm_glb rows 1..nmlat0.
  auto make_wk = [&](const std::vector<double>& z, double sym) {
    return [&, z, sym](int i, int j) {
      const int row0 = (nmlat0 - j + 1) - 1;  // 0-based row = nmlat0-j
      return sym *
             z[static_cast<std::size_t>(row0) * nmlonp1 + Col0(i, nmlon0)];
    };
  };

  // cnmmod finest grid (nint=1, i0=j0=0). Accumulates both modified c and unmodified cofum.
  // Call order matches stencils: ncoef=1(z11,sym=1), 4(z22,sym=1), 2(zc,sym=-1), 3(z2,sym=-1).
  const int nlat = nmlat0;
  const int nlon = nmlon0;

  // ---- ncoef=1: zigm11 ----
  {
    auto wk = make_wk(z11, 1.0);
    for (int j = 1; j <= nlat - 1; ++j) {
      for (int i = 1; i <= nlon; ++i) {
        const double wc = wk(i, j), we = wk(i + 1, j), ww = wk(i - 1, j);
        C(i, j, 1) += 0.5 * (wc + we);
        C(i, j, 5) += 0.5 * (wc + ww);
        C(i, j, 9) -= 0.5 * (we + 2.0 * wc + ww);
        CF(i, j, 1) += 0.5 * (wc + we);
        CF(i, j, 5) += 0.5 * (wc + ww);
        CF(i, j, 9) -= 0.5 * (we + 2.0 * wc + ww);
      }
    }
  }
  // ---- ncoef=4: zigm22 ----
  {
    auto wk = make_wk(z22, 1.0);
    for (int j = 2; j <= nlat - 1; ++j) {
      for (int i = 1; i <= nlon; ++i) {
        const double wc = wk(i, j), wn = wk(i, j + 1), ws = wk(i, j - 1);
        C(i, j, 3) += 0.5 * (wc + wn);
        C(i, j, 7) += 0.5 * (wc + ws);
        C(i, j, 9) -= 0.5 * (ws + 2.0 * wc + wn);
        CF(i, j, 3) += 0.5 * (wc + wn);
        CF(i, j, 7) += 0.5 * (wc + ws);
        CF(i, j, 9) -= 0.5 * (ws + 2.0 * wc + wn);
      }
    }
    for (int i = 1; i <= nlon; ++i) {  // low-latitude boundary j=1
      const double wc = wk(i, 1), wn = wk(i, 2);
      C(i, 1, 3) += 0.5 * (wc + wn);
      C(i, 1, 9) -= 0.5 * (wc + wn);
      CF(i, 1, 3) += 0.5 * (wc + wn);
      CF(i, 1, 9) -= 0.5 * (wc + wn);
    }
  }
  // ---- ncoef=2: zigmc (sym=-1) ----
  {
    auto wk = make_wk(zc, -1.0);
    for (int j = 2; j <= nlat - 1; ++j) {
      for (int i = 1; i <= nlon; ++i) {
        const double wc = wk(i, j), we = wk(i + 1, j), ww = wk(i - 1, j);
        C(i, j, 2) += 0.5 * (wc + we);
        C(i, j, 4) -= 0.5 * (wc + ww);
        C(i, j, 6) += 0.5 * (wc + ww);
        C(i, j, 8) -= 0.5 * (wc + we);
        const double w1 = 0.5 * (we - ww);
        CF(i, j, 2) = C(i, j, 2);
        CF(i, j, 4) = C(i, j, 4);
        CF(i, j, 6) = C(i, j, 6);
        CF(i, j, 8) = C(i, j, 8);
        CF(i, j, 3) += w1;
        CF(i, j, 7) -= w1;
        const double w2 = (C(i, j, 3) + w1) * (C(i, j, 7) - w1);
        double w3 = std::copysign(w1, C(i, j, 3) + C(i, j, 7));
        if (w2 >= 0.0) w3 = 0.0;
        C(i, j, 3) += w1 + w3;
        C(i, j, 7) -= w1 - w3;
        C(i, j, 9) -= 2.0 * w3;
      }
    }
  }
  // ---- ncoef=3: zigm2 (sym=-1) ----
  {
    auto wk = make_wk(z2, -1.0);
    for (int j = 2; j <= nlat - 1; ++j) {
      for (int i = 1; i <= nlon; ++i) {
        const double wc = wk(i, j), wn = wk(i, j + 1), ws = wk(i, j - 1);
        C(i, j, 2) += 0.5 * (wc + wn);
        C(i, j, 4) -= 0.5 * (wc + wn);
        C(i, j, 6) += 0.5 * (wc + ws);
        C(i, j, 8) -= 0.5 * (wc + ws);
        const double w1 = 0.5 * (wn - ws);
        CF(i, j, 2) = C(i, j, 2);
        CF(i, j, 4) = C(i, j, 4);
        CF(i, j, 6) = C(i, j, 6);
        CF(i, j, 8) = C(i, j, 8);
        CF(i, j, 1) += w1;
        CF(i, j, 5) -= w1;
        const double w2 = (C(i, j, 1) + w1) * (C(i, j, 5) - w1);
        double w3 = std::copysign(w1, C(i, j, 1) + C(i, j, 5));
        if (w2 >= 0.0) w3 = 0.0;
        C(i, j, 1) += w1 + w3;
        C(i, j, 5) -= w1 - w3;
        C(i, j, 9) -= 2.0 * w3;
      }
    }
    for (int i = 1; i <= nlon; ++i) {  // low-latitude boundary j=1
      const double wc = wk(i, 1), wn = wk(i, 2);
      C(i, 1, 2) += 0.5 * (wc + wn);
      C(i, 1, 4) -= 0.5 * (wc + wn);
      const double w1 = 0.5 * (wc + wn);
      CF(i, 1, 2) = C(i, 1, 2);
      CF(i, 1, 4) = C(i, 1, 4);
      CF(i, 1, 1) += w1;
      CF(i, 1, 5) -= w1;
      const double w2 = (C(i, 1, 1) + w1) * (C(i, 1, 5) - w1);
      double w3 = std::copysign(w1, C(i, 1, 1) + C(i, 1, 5));
      if (w2 >= 0.0) w3 = 0.0;
      C(i, 1, 1) += w1 + w3;
      C(i, 1, 5) -= w1 - w3;
      C(i, 1, 9) -= 2.0 * w3;
    }
  }

  // Insert RHS into slot 10 of c (stencils:3106-3112). jj = nmlath-nmlat0+j = j.
  for (int j = 1; j <= nmlat0; ++j) {
    for (int i = 1; i <= nmlon0; ++i) {
      C(i, j, 10) =
          in.rhs_glb[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)];
    }
  }
  C(nmlonp1, 1, 10) = C(1, 1, 10);

  // edges (stencils:3115,3120): pole row slots 1-8=0, slot 9=1 (both c and cofum).
  for (int i = 1; i <= nmlon0; ++i) {
    for (int n = 1; n <= 8; ++n) {
      C(i, nmlat0, n) = 0.0;
      CF(i, nmlat0, n) = 0.0;
    }
    C(i, nmlat0, 9) = 1.0;
    CF(i, nmlat0, 9) = 1.0;
  }

  // divide (stencils:3123,3128): divide slots 1-9 by cs(j) (j=1..nlat-1, pole row excluded).
  for (int n = 1; n <= 9; ++n) {
    for (int j = 1; j <= nmlat0 - 1; ++j) {
      for (int i = 1; i <= nmlon0; ++i) {
        C(i, j, n) /= cs[j - 1];
        CF(i, j, n) /= cs[j - 1];
      }
    }
  }

  // Pole rhs=1 (stencils:3131-3133).
  for (int i = 1; i <= nmlon0; ++i) C(i, nmlat0, 10) = 1.0;

  // pfrac (colath) + phihm slice (rows nmlat0..nmlat = equator -> north pole).
  const std::vector<double> pfrac = Colath(grid, sunlon_rad, oval);
  const double fac2 =
      std::pow(dlatm / (10.0 * dtr), 2);  // (dlatm/(10*dtr))^2, nint=1

  // stenmd (stencils:3172 -> stenmd, nint=1): update rhs first (using pre-modification c9), then modify stencil.
  for (int j = 1; j <= nmlat0; ++j) {
    for (int i = 1; i <= nmlon0; ++i) {
      const double pf =
          pfrac[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)];
      const double ph =
          in.phihm[static_cast<std::size_t>(nmlat0 - 1 + j - 1) * nmlonp1 +
                   (i - 1)];
      C(i, j, 10) = pf * C(i, j, 10) + (1.0 - pf) * C(i, j, 9) * fac2 * ph;
    }
  }
  for (int j = 1; j <= nmlat0; ++j) {
    for (int n = 1; n <= 8; ++n) {
      for (int i = 1; i <= nmlon0; ++i) {
        const double pf =
            pfrac[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)];
        C(i, j, n) *= pf;
        CF(i, j, n) *= pf;
      }
    }
    for (int i = 1; i <= nmlon0; ++i) {
      const double pf =
          pfrac[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)];
      C(i, j, 9) = C(i, j, 9) * pf + (1.0 - pf) * C(i, j, 9) * fac2;
      CF(i, j, 9) = CF(i, j, 9) * pf + (1.0 - pf) * CF(i, j, 9) * fac2;
    }
  }

  DynamoCoeffOutput out;
  out.nmlon0 = nmlon0;
  out.nmlat0 = nmlat0;
  out.nmlonp1 = nmlonp1;
  out.nmlat = nmlat;
  out.cofum = std::move(cofum);
  out.pfrac = std::move(pfrac);
  out.c0rhs.resize(static_cast<std::size_t>(nmlon0) * nmlat0);
  for (int j = 1; j <= nmlat0; ++j) {
    for (int i = 1; i <= nmlon0; ++i) {
      out.c0rhs[static_cast<std::size_t>(j - 1) * nmlon0 + (i - 1)] =
          C(i, j, 10);
    }
  }
  return out;
}

}  // namespace tiegcm
