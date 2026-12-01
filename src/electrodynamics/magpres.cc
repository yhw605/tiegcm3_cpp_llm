#include "magpres.h"

#include <algorithm>
#include <cmath>

namespace tiegcm {
namespace {

constexpr double kMatm = 1.6605e-24;
constexpr double kBoltz = 1.38e-16;
constexpr double kGrav = 870.0;
constexpr double kRe = 6.37122e8;
constexpr double kH0 = 9.0e6;
constexpr double kR0 = kRe + kH0;
constexpr double kRmassO2 = 32.0;
constexpr double kRmassO1 = 16.0;
constexpr double kRmassN4s = 14.0;
constexpr double kRmassN2 = 28.0;
constexpr double kRmassNo = 30.0;

double Ylatg(int lat, double dlatg, double pi) {
  return -0.5 * (pi - dlatg) + (lat - 1) * dlatg;
}

}  // namespace

MagpresOutput MagneticPressureGravity(const MagpresInput& in) {
  MagpresOutput out;
  out.nlon = in.nlon;
  out.nlat = in.nlat;
  out.nlevp1 = in.nlevp1;
  const std::size_t nout =
      static_cast<std::size_t>(in.nlevp1) * in.Nlonp4() * std::max(in.nlat, 0);
  out.je1.assign(nout, 0.0);
  out.je2.assign(nout, 0.0);
  MagneticPressureGravityBlock(in, 3, in.nlon + 2, 1, in.nlat, &out);
  FillMagpresPeriodicColumns(&out);
  return out;
}

void MagneticPressureGravityBlock(const MagpresInput& in, const int i_begin,
                                  const int i_end, const int lat_begin,
                                  const int lat_end, MagpresOutput* out) {
  const int nlon = in.nlon;
  const int nlat = in.nlat;
  const int nlevp1 = in.nlevp1;
  const int nlonp4 = in.Nlonp4();
  if (i_begin > i_end || lat_begin > lat_end || nlon < 2 || nlat < 1 ||
      nlevp1 < 3) {
    return;
  }
  const double pi = 4.0 * std::atan(1.0);
  const double dlatg = pi / nlat;
  const double dlong = 2.0 * pi / nlon;
  const double fac = 10.0 * kGrav * kMatm;
  const int lonbeg = 3;
  const int lonend = nlon + 2;

  for (int lat = lat_begin; lat <= lat_end; ++lat) {
    const double fac_horlon =
        1.0 / (2.0 * dlong * std::cos(Ylatg(lat, dlatg, pi)));
    const double fac_horlat = 2.0 * dlatg;
    for (int i = i_begin; i <= i_end; ++i) {
      const int geo = i - 2;
      const int di = (i <= nlon + 1) ? i : i - nlon;
      const double sinalat = std::sin(in.alatm[in.Geo(geo, lat)]);
      const double clm2 = 1.0 - sinalat * sinalat;
      const double xb = in.xb[in.Geo(geo, lat)];
      const double yb = in.yb[in.Geo(geo, lat)];
      const double zb = in.zb[in.Geo(geo, lat)];
      const double bmod = in.bmod[in.Geo(geo, lat)];
      const double d11 = in.dvec[in.Dvec(di, lat, 1, 1)];
      const double d21 = in.dvec[in.Dvec(di, lat, 2, 1)];
      const double d31 = in.dvec[in.Dvec(di, lat, 3, 1)];
      const double d12 = in.dvec[in.Dvec(di, lat, 1, 2)];
      const double d22 = in.dvec[in.Dvec(di, lat, 2, 2)];
      const double d32 = in.dvec[in.Dvec(di, lat, 3, 2)];
      const double dee = in.dddarr[in.Interior(di, lat)];
      // Raw column with fastest-varying k: Plasma/At use linear layout (j*W+i)*nlev+(k-1);
      // precompute base pointers once so the inner loop traverses contiguous k. Separate base pointers for i/lat stencil neighbors.
      const double* __restrict__ zp = in.z.data() + in.Plasma(1, i, lat);
      const double* __restrict__ opp = in.op.data() + in.Plasma(1, i, lat);
      const double* __restrict__ o2pp = in.o2p.data() + in.Plasma(1, i, lat);
      const double* __restrict__ npp = in.nplus.data() + in.Plasma(1, i, lat);
      const double* __restrict__ n2pp = in.n2p.data() + in.Plasma(1, i, lat);
      const double* __restrict__ nopp = in.nop.data() + in.Plasma(1, i, lat);
      const double* __restrict__ tep = in.te.data() + in.Plasma(1, i, lat);
      const double* __restrict__ tip = in.ti.data() + in.Plasma(1, i, lat);
      const double* __restrict__ nep = in.ne.data() + in.Plasma(1, i, lat);
      const double* __restrict__ neE = in.ne.data() + in.Plasma(1, i + 1, lat);
      const double* __restrict__ teE = in.te.data() + in.Plasma(1, i + 1, lat);
      const double* __restrict__ tiE = in.ti.data() + in.Plasma(1, i + 1, lat);
      const double* __restrict__ neW = in.ne.data() + in.Plasma(1, i - 1, lat);
      const double* __restrict__ teW = in.te.data() + in.Plasma(1, i - 1, lat);
      const double* __restrict__ tiW = in.ti.data() + in.Plasma(1, i - 1, lat);
      const double* __restrict__ neN = in.ne.data() + in.Plasma(1, i, lat + 1);
      const double* __restrict__ teN = in.te.data() + in.Plasma(1, i, lat + 1);
      const double* __restrict__ tiN = in.ti.data() + in.Plasma(1, i, lat + 1);
      const double* __restrict__ neS = in.ne.data() + in.Plasma(1, i, lat - 1);
      const double* __restrict__ teS = in.te.data() + in.Plasma(1, i, lat - 1);
      const double* __restrict__ tiS = in.ti.data() + in.Plasma(1, i, lat - 1);
      double* __restrict__ je1p = out->je1.data() + out->At(1, i, lat);
      double* __restrict__ je2p = out->je2.data() + out->At(1, i, lat);
      // Common body excluding sumtm/sumtp (first/last k branches passed via arguments, matching
      // the original per-cell evaluation order verbatim). The lat branch is uniform across the row and does not block vectorization.
      const auto cell = [&](std::size_t n, double sumt, double sumtm,
                            double sumtp) __attribute__((always_inline)) {
        const double halfz = 0.5 * (zp[n] + zp[n + 1]);
        const double fac_hgt = (kRe + halfz) / (kRe + kH0);
        const double rho = opp[n] * kRmassO1 + o2pp[n] * kRmassO2 +
                           npp[n] * kRmassN4s + n2pp[n] * kRmassN2 +
                           nopp[n] * kRmassNo;
        const double jgrav = -rho * fac / (fac_hgt * fac_hgt);
        const double halfne = 0.5 * (nep[n] + nep[n + 1]);
        const double dz = zp[n + 1] - zp[n];
        const double gne = (nep[n] - nep[n + 1]) / dz;
        const double tk = 0.5 * (sumt + sumtm);
        const double tkp = 0.5 * (sumtp + sumt);
        const double gt = (tk - tkp) / dz;
        double jmagp_vert = 10.0 * kBoltz * (gne * sumt + gt * halfne);

        const double horlon_ne_raw =
            0.5 * (neE[n] + neE[n + 1]) - 0.5 * (neW[n] + neW[n + 1]);
        const double horlon_t_raw = teE[n] + tiE[n] - (teW[n] + tiW[n]);
        const double horlon_ne = horlon_ne_raw * sumt;
        const double horlon_t = horlon_t_raw * halfne;
        double jmagp_horlon = -10.0 * kBoltz * (horlon_ne + horlon_t) *
                              fac_horlon / (kRe + halfz);

        // magpres_g.F:173 checks `lat /= 1 .or. lat /= nlat`, which is always true when nlat>1,
        // so the polar zero branch is unreachable. The subtracted k+1 term reads lat+1, matching the added term's latitude.
        // Branch is uniform across the row: compute unconditionally then select with ternary so predication does not block vectorization;
        // the degenerate nlat==1 case still takes 0 (verbatim equivalent to the original).
        const double horlat_ne_raw =
            0.5 * (neN[n] + neN[n + 1]) - 0.5 * (neS[n] + neN[n + 1]);
        const double horlat_t_raw = teN[n] + tiN[n] - (teS[n] + tiS[n]);
        const double horlat_ne = horlat_ne_raw * sumt;
        const double horlat_t = horlat_t_raw * halfne;
        const double jmagp_horlat_raw = -10.0 * kBoltz *
                                        (horlat_ne + horlat_t) /
                                        (fac_horlat * (kRe + halfz));
        const double jmagp_horlat =
            (lat != 1 || lat != nlat) ? jmagp_horlat_raw : 0.0;

        const double oB2 = fac_hgt * fac_hgt * fac_hgt / (bmod * bmod);
        const double j_glon =
            (-jmagp_horlat * zb - (jmagp_vert + jgrav) * xb) * oB2;
        const double j_glat =
            ((jmagp_vert + jgrav) * yb + jmagp_horlon * zb) * oB2;
        const double j_gz = (jmagp_horlon * xb - jmagp_horlat * yb) * oB2;

        const double r0or = kR0 / (kR0 + halfz - kH0);
        const double hgt1 = r0or * std::sqrt(r0or);
        const double hgt2 =
            hgt1 * std::sqrt((4.0 - 3.0 * clm2) / (4.0 - 3.0 * r0or * clm2));
        je1p[n] = (d11 * j_glon + d21 * j_glat + d31 * j_gz) / hgt2 / dee;
        je2p[n] = (d12 * j_glon + d22 * j_glat + d32 * j_gz) / hgt1 / dee;
      };
      // k=1: forward difference for sumtm; when k==nlevp1-1 (nlevp1==2), sumtp takes 2*sumt-sumtm,
      // matching the original loop hitting both k==1 and k==nlevp1-1.
      {
        const double sumt = tep[0] + tip[0];
        const double sumtm = 2.0 * tep[0] - tep[1] + 2.0 * tip[0] - tip[1];
        const double sumtp = nlevp1 == 2 ? 2.0 * sumt - sumtm : tep[1] + tip[1];
        cell(0, sumt, sumtm, sumtp);
      }
#pragma GCC ivdep
      for (int k = 2; k <= nlevp1 - 2; ++k) {
        const std::size_t n = static_cast<std::size_t>(k - 1);
        const double sumt = tep[n] + tip[n];
        const double sumtm = tep[n - 1] + tip[n - 1];
        const double sumtp = tep[n + 1] + tip[n + 1];
        cell(n, sumt, sumtm, sumtp);
      }
      if (nlevp1 > 2) {
        const std::size_t n = static_cast<std::size_t>(nlevp1 - 2);
        const double sumt = tep[n] + tip[n];
        const double sumtm = tep[n - 1] + tip[n - 1];
        const double sumtp = 2.0 * sumt - sumtm;
        cell(n, sumt, sumtm, sumtp);
      }

      const int ktop = nlevp1;
      out->je1[out->At(ktop, i, lat)] =
          1.5 * out->je1[out->At(ktop - 1, i, lat)] -
          0.5 * out->je1[out->At(ktop - 2, i, lat)];
      out->je2[out->At(ktop, i, lat)] =
          1.5 * out->je2[out->At(ktop - 1, i, lat)] -
          0.5 * out->je2[out->At(ktop - 2, i, lat)];
    }
  }
}

void FillMagpresPeriodicColumns(MagpresOutput* out) {
  const int nlon = out->nlon;
  const int nlat = out->nlat;
  const int nlevp1 = out->nlevp1;
  const int nlonp4 = nlon + 4;
  // np=1 branch of mp_periodic_f3d.
  for (int lat = 1; lat <= nlat; ++lat) {
    for (int k = 1; k <= nlevp1; ++k) {
      out->je1[out->At(k, 1, lat)] = out->je1[out->At(k, nlon + 1, lat)];
      out->je2[out->At(k, 1, lat)] = out->je2[out->At(k, nlon + 1, lat)];
      out->je1[out->At(k, 2, lat)] = out->je1[out->At(k, nlon + 2, lat)];
      out->je2[out->At(k, 2, lat)] = out->je2[out->At(k, nlon + 2, lat)];
      out->je1[out->At(k, nlonp4 - 1, lat)] = out->je1[out->At(k, 3, lat)];
      out->je2[out->At(k, nlonp4 - 1, lat)] = out->je2[out->At(k, 3, lat)];
      out->je1[out->At(k, nlonp4, lat)] = out->je1[out->At(k, 4, lat)];
      out->je2[out->At(k, nlonp4, lat)] = out->je2[out->At(k, 4, lat)];
    }
  }
}

}  // namespace tiegcm
