#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>

#include "magpres.h"

namespace {
constexpr double kMatm = 1.6605e-24;
constexpr double kBoltz = 1.38e-16;
constexpr double kGrav = 870.0;
constexpr double kRe = 6.37122e8;
constexpr double kH0 = 9.0e6;
constexpr double kR0 = kRe + kH0;

tiegcm::MagpresInput Blank(int nlon, int nlat, int nlevp1) {
  tiegcm::MagpresInput in;
  in.nlon = nlon;
  in.nlat = nlat;
  in.nlevp1 = nlevp1;
  const std::size_t plasma =
      static_cast<std::size_t>(nlat + 2) * in.Nlonp4() * nlevp1;
  for (auto* v : {&in.z, &in.te, &in.ti, &in.ne, &in.op, &in.o2p, &in.nplus,
                  &in.n2p, &in.nop})
    v->assign(plasma, 0.0);
  const std::size_t geo = static_cast<std::size_t>(nlat + 2) * in.Nlonp1();
  for (auto* v : {&in.xb, &in.yb, &in.zb, &in.bmod, &in.alatm})
    v->assign(geo, 0.0);
  const std::size_t interior = static_cast<std::size_t>(nlat) * in.Nlonp1();
  in.dvec.assign(interior * 6, 0.0);
  in.dddarr.assign(interior, 0.0);
  return in;
}

void FillHeight(tiegcm::MagpresInput* in) {
  for (int j = 0; j <= in->nlat + 1; ++j) {
    for (int i = 1; i <= in->Nlonp4(); ++i) {
      for (int k = 1; k <= in->nlevp1; ++k) {
        in->z[in->Plasma(k, i, j)] = 1.0e7 * k;
      }
    }
  }
}

// je1/je2 with only the gravity term (zero pressure gradient: te=ti=ne=0).
void GravityOnly(double halfz, double rho, double xb, double yb, double bmod,
                 double d11, double d21, double dee, double alatm, double* je1,
                 double* je2) {
  const double fac_hgt = (kRe + halfz) / (kRe + kH0);
  const double jgrav = -rho * (10.0 * kGrav * kMatm) / (fac_hgt * fac_hgt);
  const double oB2 = fac_hgt * fac_hgt * fac_hgt / (bmod * bmod);
  const double j_glon = -(jgrav)*xb * oB2;
  const double j_glat = jgrav * yb * oB2;
  const double clm2 = 1.0 - std::sin(alatm) * std::sin(alatm);
  const double r0or = kR0 / (kR0 + halfz - kH0);
  const double hgt1 = std::pow(r0or, 1.5);
  const double hgt2 =
      hgt1 * std::sqrt((4.0 - 3.0 * clm2) / (4.0 - 3.0 * r0or * clm2));
  *je1 = (d11 * j_glon) / hgt2 / dee;
  *je2 = (d21 * j_glat) / hgt1 / dee;
}

}  // namespace

TEST(Magpres, GravityCurrentMatchesTheClosedForm) {
  auto in = Blank(4, 3, 4);
  FillHeight(&in);
  for (double& v : in.op) v = 1.0e5;
  for (int j = 0; j <= in.nlat + 1; ++j) {
    for (int i = 1; i <= in.Nlonp1(); ++i) {
      in.xb[in.Geo(i, j)] = 0.2;
      in.yb[in.Geo(i, j)] = 0.1;
      in.zb[in.Geo(i, j)] = -0.4;
      in.bmod[in.Geo(i, j)] = 0.5;
    }
  }
  for (int j = 1; j <= in.nlat; ++j) {
    for (int i = 1; i <= in.Nlonp1(); ++i) {
      in.dvec[in.Dvec(i, j, 1, 1)] = 1.0;
      in.dvec[in.Dvec(i, j, 2, 2)] = 1.0;
      in.dddarr[in.Interior(i, j)] = 2.0;
    }
  }

  const auto out = tiegcm::MagneticPressureGravity(in);
  const double halfz = 1.0e7 * 2.5;  // midpoint of k=2 and k=3
  const double rho = 1.0e5 * 16.0;
  double je1 = 0.0, je2 = 0.0;
  GravityOnly(halfz, rho, 0.2, 0.1, 0.5, 1.0, 1.0, 2.0, 0.0, &je1, &je2);
  EXPECT_NEAR(out.je1[out.At(2, 3, 2)], je1, std::abs(je1) * 1e-12);
  EXPECT_NEAR(out.je2[out.At(2, 3, 2)], je2, std::abs(je2) * 1e-12);
  EXPECT_GT(std::abs(je1), 0.0);

  const double top =
      1.5 * out.je1[out.At(3, 3, 2)] - 0.5 * out.je1[out.At(2, 3, 2)];
  EXPECT_NEAR(out.je1[out.At(4, 3, 2)], top, std::abs(top) * 1e-12);
  // Periodic columns: i=1 copies i=nlon+1; east halo copies first two interior columns.
  EXPECT_DOUBLE_EQ(out.je1[out.At(2, 1, 2)], out.je1[out.At(2, 5, 2)]);
  EXPECT_DOUBLE_EQ(out.je1[out.At(2, 7, 2)], out.je1[out.At(2, 3, 2)]);
  EXPECT_DOUBLE_EQ(out.je1[out.At(2, 8, 2)], out.je1[out.At(2, 4, 2)]);
}

TEST(Magpres, DvecUsesModelLongitudeAndBUsesGeographic) {
  auto in = Blank(4, 3, 4);
  FillHeight(&in);
  for (double& v : in.op) v = 1.0e5;
  for (int j = 0; j <= in.nlat + 1; ++j) {
    for (int i = 1; i <= in.Nlonp1(); ++i) {
      in.xb[in.Geo(i, j)] = 0.2;
      in.bmod[in.Geo(i, j)] = 50.0;
    }
  }
  // Model longitude i=3 maps to geographic index 1: B uses 0.5 at idx 1, dvec uses model idx 3.
  for (int j = 1; j <= in.nlat; ++j) {
    in.bmod[in.Geo(1, j)] = 0.5;
    in.dvec[in.Dvec(1, j, 1, 1)] = 0.0;
    in.dvec[in.Dvec(3, j, 1, 1)] = 1.0;
    in.dddarr[in.Interior(3, j)] = 2.0;
    in.dddarr[in.Interior(1, j)] = 2.0;
  }
  const auto out = tiegcm::MagneticPressureGravity(in);
  const double halfz = 1.0e7 * 2.5;
  double je1 = 0.0, je2 = 0.0;
  GravityOnly(halfz, 1.0e5 * 16.0, 0.2, 0.0, 0.5, 1.0, 0.0, 2.0, 0.0, &je1,
              &je2);
  EXPECT_NEAR(out.je1[out.At(2, 3, 2)], je1, std::abs(je1) * 1e-12);
}

TEST(Magpres, LatitudinalNeGradientKeepsTheFortranIndex) {
  auto in = Blank(4, 3, 4);
  FillHeight(&in);
  for (int j = 0; j <= in.nlat + 1; ++j) {
    for (int i = 1; i <= in.Nlonp4(); ++i) {
      for (int k = 1; k <= in.nlevp1; ++k) {
        in.te[in.Plasma(k, i, j)] = 100.0;
        in.ti[in.Plasma(k, i, j)] = 100.0;
      }
    }
  }
  for (int j = 0; j <= in.nlat + 1; ++j) {
    for (int i = 1; i <= in.Nlonp1(); ++i) {
      in.zb[in.Geo(i, j)] = -0.4;
      in.bmod[in.Geo(i, j)] = 0.5;
    }
  }
  for (int j = 1; j <= in.nlat; ++j) {
    for (int i = 1; i <= in.Nlonp1(); ++i) {
      in.dvec[in.Dvec(i, j, 1, 1)] = 1.0;
      in.dddarr[in.Interior(i, j)] = 2.0;
    }
  }
  // Place electrons only at the south neighbor's upper level. The subtracted k+1 term reads lat+1, so this entry does not enter the gradient.
  in.ne[in.Plasma(3, 3, 1)] = 1.0e6;
  auto out = tiegcm::MagneticPressureGravity(in);
  EXPECT_NEAR(out.je1[out.At(2, 3, 2)], 0.0, 1e-30);

  in.ne[in.Plasma(3, 3, 1)] = 0.0;
  in.ne[in.Plasma(2, 3, 3)] = 1.0e6;
  out = tiegcm::MagneticPressureGravity(in);
  const double pi = 4.0 * std::atan(1.0);
  const double dlatg = pi / 3.0;
  const double halfz = 1.0e7 * 2.5;
  const double fac_hgt = (kRe + halfz) / (kRe + kH0);
  const double oB2 = fac_hgt * fac_hgt * fac_hgt / (0.5 * 0.5);
  const double horlat_ne = 0.5 * 1.0e6 * 200.0;
  const double jmagp_horlat =
      -10.0 * kBoltz * horlat_ne / (2.0 * dlatg * (kRe + halfz));
  const double j_glon = -jmagp_horlat * (-0.4) * oB2;
  const double r0or = kR0 / (kR0 + halfz - kH0);
  const double hgt1 = std::pow(r0or, 1.5);
  const double hgt2 = hgt1 * std::sqrt(1.0 / (4.0 - 3.0 * r0or));
  const double je1 = j_glon / hgt2 / 2.0;
  EXPECT_NEAR(out.je1[out.At(2, 3, 2)], je1, std::abs(je1) * 1e-12);
  EXPECT_GT(std::abs(je1), 0.0);
}
