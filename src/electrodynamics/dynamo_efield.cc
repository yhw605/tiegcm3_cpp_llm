#include "dynamo_efield.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace tiegcm {
namespace {

constexpr double kPiDyn = 3.14159265358979312;

}  // namespace

std::expected<EField2DOutput, std::string> DynamoEField2D(
    const EField2DInput& in) {
  const int nmlat = in.nmlat;
  const int nmlon = in.nmlon;
  const int nmlonp1 = nmlon + 1;
  const int nmlath = (nmlat + 1) / 2;

  if (nmlat < 5 || nmlon < 4) {
    return std::unexpected("DynamoEField2D: 网格过小");
  }
  const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * nmlat;
  if (in.phim2d.size() != n2) {
    return std::unexpected("DynamoEField2D: phim2d 尺寸应为 nmlonp1*nmlat");
  }
  if (static_cast<int>(in.dt0dts.size()) != nmlat ||
      static_cast<int>(in.dt1dts.size()) != nmlat ||
      static_cast<int>(in.rcos0s.size()) != nmlat) {
    return std::unexpected(
        "DynamoEField2D: dt0dts/dt1dts/rcos0s 尺寸应为 nmlat");
  }

  const double dlatm = kPiDyn / static_cast<double>(nmlat - 1);
  const double dlonm = 2.0 * kPiDyn / static_cast<double>(nmlon);
  const double r0m = in.r0 * 1.0e-2;  // Earth radius (m)

  // phim2d accessor: periodic longitude halo (i=0 -> nmlon, i=nmlonp1+1 -> 2);
  // clamp latitude halos (polar-row ed2/elam are overwritten below, so edge values do not matter).
  auto ph = [&](int i, int j) -> double {
    int ii = i;
    if (i == 0)
      ii = nmlon;
    else if (i == nmlonp1 + 1)
      ii = 2;
    int jj = std::clamp(j, 1, nmlat);
    return in.phim2d[static_cast<std::size_t>(jj - 1) * nmlonp1 + (ii - 1)];
  };
  auto idx = [&](int i, int j) {
    return static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
  };

  EField2DOutput o;
  o.ed1.assign(n2, 0.0);
  o.ed2.assign(n2, 0.0);
  o.ephi.assign(n2, 0.0);
  o.elam.assign(n2, 0.0);

  // ed1 / ephi (zonal), j=2..nmlat-1:
  for (int j = 2; j <= nmlat - 1; ++j) {
    const double csth0 = std::cos(-kPiDyn / 2.0 + (j - 1) * dlatm);
    for (int i = 1; i <= nmlonp1; ++i) {
      const double d = -(ph(i + 1, j) - ph(i - 1, j)) / (2.0 * dlonm * csth0) *
                       in.rcos0s[j - 1] / r0m;
      o.ed1[idx(i, j)] = d;
      o.ephi[idx(i, j)] = d * r0m;
    }
  }

  // ed2 / elam (meridional), southern hemisphere j<nmlath:
  for (int j = 1; j <= nmlath - 1; ++j) {
    for (int i = 1; i <= nmlonp1; ++i) {
      const double dphi = ph(i, j + 1) - ph(i, j - 1);
      o.ed2[idx(i, j)] = -dphi / (2.0 * dlatm) * in.dt1dts[j - 1] / r0m;
      o.elam[idx(i, j)] = -dphi / (2.0 * dlatm) * in.dt0dts[j - 1];
    }
  }
  // Northern hemisphere j>nmlath (ed2 flips sign, elam unchanged):
  for (int j = nmlath + 1; j <= nmlat; ++j) {
    for (int i = 1; i <= nmlonp1; ++i) {
      const double dphi = ph(i, j + 1) - ph(i, j - 1);
      o.ed2[idx(i, j)] = dphi / (2.0 * dlatm) * in.dt1dts[j - 1] / r0m;
      o.elam[idx(i, j)] = -dphi / (2.0 * dlatm) * in.dt0dts[j - 1];
    }
  }

  // Poles: 4-neighbor average (fpole2d uses ed1/ed2/ephi/elam at j=2/3/nmlat-1/nmlat-2).
  // fpole(i,b,f): b=1->j2, 3->j(nmlat-1); f=1 ed1, 2 ed2, 3 ephi, 4 elam.
  auto fpole = [&](int i, int band_j, int f) -> double {
    const std::vector<double>* fld = (f == 1)   ? &o.ed1
                                     : (f == 2) ? &o.ed2
                                     : (f == 3) ? &o.ephi
                                                : &o.elam;
    return (*fld)[idx(i, band_j)];
  };
  for (int i = 1; i <= nmlonp1; ++i) {
    int ip1 = i + nmlon / 4;
    if (ip1 > nmlonp1) ip1 -= nmlon;
    int ip2 = i + nmlon / 2;
    if (ip2 > nmlonp1) ip2 -= nmlon;
    int ip3 = i + 3 * nmlon / 4;
    if (ip3 > nmlonp1) ip3 -= nmlon;
    for (int hemi = 0; hemi < 2; ++hemi) {
      const int bj = (hemi == 0) ? 2 : nmlat - 1;  // band j (south=2, north=nmlat-1)
      const int jp = (hemi == 0) ? 1 : nmlat;      // target polar row
      o.ed1[idx(i, jp)] = 0.25 * (fpole(i, bj, 1) - fpole(ip2, bj, 1) +
                                  fpole(ip1, bj, 2) - fpole(ip3, bj, 2));
      o.ed2[idx(i, jp)] = 0.25 * (fpole(i, bj, 2) - fpole(ip2, bj, 2) -
                                  fpole(ip1, bj, 1) + fpole(ip3, bj, 1));
      o.ephi[idx(i, jp)] = 0.25 * (fpole(i, bj, 3) - fpole(ip2, bj, 3) +
                                   fpole(ip1, bj, 4) - fpole(ip3, bj, 4));
      o.elam[idx(i, jp)] = 0.25 * (fpole(i, bj, 4) - fpole(ip2, bj, 4) -
                                   fpole(ip1, bj, 3) + fpole(ip3, bj, 3));
    }
  }

  // Equator: quadratic polynomial derivative (feq_jpm3 = phim2d at eq-3..eq+3).
  auto feq3 = [&](int i, int m) -> double {
    int ii = (i == nmlonp1) ? 1 : i;  // periodic column
    return ph(ii, nmlath + m);
  };
  for (int i = 1; i <= nmlonp1; ++i) {
    // j = nmlath-1
    o.ed2[idx(i, nmlath - 1)] =
        (4.0 * feq3(i, -2) - feq3(i, -3) - 3.0 * feq3(i, -1)) / (2.0 * dlatm) *
        in.dt1dts[nmlath - 2] / r0m;
    // j = nmlath
    const double eqd =
        (4.0 * feq3(i, 1) - feq3(i, 2) - 3.0 * feq3(i, 0)) / (2.0 * dlatm);
    o.ed2[idx(i, nmlath)] = eqd * in.dt1dts[nmlath - 1] / r0m;
    o.elam[idx(i, nmlath)] = eqd;
    // j = nmlath+1
    o.ed2[idx(i, nmlath + 1)] =
        (4.0 * feq3(i, 2) - feq3(i, 3) - 3.0 * feq3(i, 1)) / (2.0 * dlatm) *
        in.dt1dts[nmlath] / r0m;
  }

  return o;
}

std::expected<void, std::string> DynamoEField3DInto(const EField3DInput& in,
                                                    EField3DOutput* out) {
  if (out == nullptr) {
    return std::unexpected("DynamoEField3DInto: out 为空");
  }
  const int nmlat = in.nmlat;
  const int nmlon = in.nmlon;
  const int nmlonp1 = nmlon + 1;
  const int nmlev = in.nmlev;

  if (nmlat < 5 || nmlon < 4 || nmlev < 3) {
    return std::unexpected("DynamoEField3D: 网格/层数过小");
  }
  const std::size_t n3 = static_cast<std::size_t>(nmlonp1) * nmlat *
                         static_cast<std::size_t>(nmlev);
  if (in.phim3d.size() != n3) {
    return std::unexpected(
        "DynamoEField3D: phim3d 尺寸应为 nmlonp1*nmlat*nmlev");
  }
  if (static_cast<int>(in.dt0dts.size()) != nmlat ||
      static_cast<int>(in.rcos0s.size()) != nmlat) {
    return std::unexpected("DynamoEField3D: dt0dts/rcos0s 尺寸应为 nmlat");
  }

  const double dlatm = kPiDyn / static_cast<double>(nmlat - 1);
  const double dlonm = 2.0 * kPiDyn / static_cast<double>(nmlon);

  auto idx3 = [&](int i, int j, int k) {
    return (static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)) *
               static_cast<std::size_t>(nmlev) +
           (k - 1);
  };
  EField3DOutput& o = *out;
  const bool first_alloc = (o.ephi3d.size() != n3);
  o.ephi3d.resize(n3);
  o.elam3d.resize(n3);
  o.emz3d.resize(n3);
  if (first_alloc) {
    std::fill(o.ephi3d.begin(), o.ephi3d.end(), 0.0);
    std::fill(o.elam3d.begin(), o.elam3d.end(), 0.0);
    std::fill(o.emz3d.begin(), o.emz3d.end(), 0.0);
  }

  const double* __restrict__ phi = in.phim3d.data();
  double* __restrict__ elam3d = o.elam3d.data();
  double* __restrict__ ephi3d = o.ephi3d.data();
  double* __restrict__ emz3d = o.emz3d.data();
  const std::size_t row_stride =
      static_cast<std::size_t>(nmlonp1) * static_cast<std::size_t>(nmlev);
  const double dlam = 2.0 * dlatm;

  const int j_first = in.j_first > 0 ? in.j_first : 1;
  const int j_last = in.j_last > 0 ? in.j_last : nmlat;

  // When computing only a band of rows, polar rows (1 and nmlat) of ephi3d outside
  // j_first..j_last are zeroed only on first allocation; all rows in j_first..j_last
  // are written, with emz3d kept at 0 for k=0 and k=nmlev-1.
  for (int j = j_first; j <= j_last; ++j) {
    const double dt0 = in.dt0dts[j - 1];
    const std::size_t at =
        static_cast<std::size_t>(j - 1) * row_stride;  // row start (0-based)
    const bool interior_j = (j >= 2 && j <= nmlat - 1);
    const double den =
        interior_j ? (2.0 * dlonm) * std::cos(-kPiDyn / 2.0 + (j - 1) * dlatm)
                   : 1.0;
    const double rc = in.rcos0s[j - 1];

    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t col = at + static_cast<std::size_t>(i - 1) * nmlev;
      std::size_t up = col + row_stride;  // row j+1
      std::size_t dn = col - row_stride;  // row j-1
      if (j == nmlat) {  // across pole: opposite near-pole row nmlat-1, shifted by half circumference
        const std::size_t ii = 1 + (i - 1 + nmlon / 2) % nmlon;  // 1-based column
        up = static_cast<std::size_t>(nmlat - 2) * row_stride +
             (ii - 1) * static_cast<std::size_t>(nmlev);
      }
      if (j == 1) {  // across pole: row 2
        const std::size_t ii = 1 + (i - 1 + nmlon / 2) % nmlon;
        dn = row_stride + (ii - 1) * static_cast<std::size_t>(nmlev);
      }
      const double* __restrict__ pc = phi + col;
      const double* __restrict__ pu = phi + up;
      const double* __restrict__ pd = phi + dn;
      double* __restrict__ plam = elam3d + col;
      double* __restrict__ pmz = emz3d + col;
      if (interior_j) {
        const int ie = i + 1 == nmlonp1 + 1 ? 2 : i + 1;
        const int iw = i - 1 == 0 ? nmlon : i - 1;
        const double* __restrict__ pe =
            phi + at +
            static_cast<std::size_t>(ie - 1) * static_cast<std::size_t>(nmlev);
        const double* __restrict__ pw =
            phi + at +
            static_cast<std::size_t>(iw - 1) * static_cast<std::size_t>(nmlev);
        double* __restrict__ pephi = ephi3d + col;
#pragma GCC ivdep
        for (int k = 0; k < nmlev; ++k) {
          plam[k] = -(pu[k] - pd[k]) / dlam * dt0;
          pephi[k] = -(pe[k] - pw[k]) / den * rc;
        }
      } else {
#pragma GCC ivdep
        for (int k = 0; k < nmlev; ++k) {
          plam[k] = -(pu[k] - pd[k]) / dlam * dt0;
        }
      }
      pmz[0] = 0.0;
#pragma GCC ivdep
      for (int k = 1; k <= nmlev - 2; ++k) {
        pmz[k] = -(pc[k + 1] - pc[k - 1]);
      }
      pmz[nmlev - 1] = 0.0;
    }
    if (j == 1) {
      for (int i = 1; i <= nmlonp1; ++i) {
        const int is = 1 + (i - 1 + nmlon / 4) % nmlon;  // south pole offset
        for (int k = 1; k <= nmlev; ++k) {
          o.ephi3d[idx3(i, 1, k)] = o.elam3d[idx3(is, 1, k)];
        }
      }
    }
    if (j == nmlat) {
      for (int i = 1; i <= nmlonp1; ++i) {
        const int ino = 1 + (i - 1 + (3 * nmlon) / 4) % nmlon;  // north pole offset
        for (int k = 1; k <= nmlev; ++k) {
          o.ephi3d[idx3(i, nmlat, k)] = o.elam3d[idx3(ino, nmlat, k)];
        }
      }
    }
  }

  return {};
}

std::expected<EField3DOutput, std::string> DynamoEField3D(
    const EField3DInput& in) {
  EField3DOutput o;
  if (auto ok = DynamoEField3DInto(in, &o); !ok) {
    return std::unexpected(ok.error());
  }
  return o;
}

}  // namespace tiegcm
