#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <vector>

#include "dynamo_inputs.h"
#include "regrid.h"

namespace {

std::vector<double> RegularCoords(const std::vector<double>& lon,
                                  const std::vector<double>& lat,
                                  bool want_lon) {
  std::vector<double> out(lon.size() * lat.size());
  for (int j = 0; j < static_cast<int>(lat.size()); ++j) {
    for (int i = 0; i < static_cast<int>(lon.size()); ++i) {
      out[j * lon.size() + i] = want_lon ? lon[i] : lat[j];
    }
  }
  return out;
}

}  // namespace

TEST(Regrid, RegularLatitudeIsExactAndPolesAverageTheEdge) {
  const std::vector<double> lon = {-180, -90, 0, 90};
  const std::vector<double> lat = {-45, 0, 45};
  const auto slon = RegularCoords(lon, lat, true);
  const auto slat = RegularCoords(lon, lat, false);
  std::vector<double> field(slon.size());
  for (int j = 0; j < 3; ++j) {
    for (int i = 0; i < 4; ++i) field[j * 4 + i] = lat[j];
  }
  const std::vector<double> dlon = {-135, 0, 0};
  const std::vector<double> dlat = {0, 60, -60};
  const auto map = tiegcm::BuildBilinearMap(4, 3, slon, slat, dlon, dlat);
  std::vector<double> out(3);
  tiegcm::ApplyRegrid(map, 1, field, out);
  EXPECT_NEAR(out[0], 0.0, 1e-12);
  EXPECT_NEAR(out[1], 45.0, 1e-12);
  EXPECT_NEAR(out[2], -45.0, 1e-12);
}

// The map parameters must be the parameters of the "bilinear surface through
// the four source-node unit vectors", rather than linear fractions in the
// lon-lat plane—this was established in §6.91 by fitting ESMF weights across
// the full grid (planar fractions differ by up to 2.8e-3 of a cell, whereas
// switching to the surface aligns with ESMF to 1e-8). The criterion is
// non-circular: interpolating the three Cartesian coordinate fields separately
// must yield a vector **collinear** with the target point's unit vector (by
// definition of surface parameters, P(s,t) || D); planar fractions skew the
// direction by tens of arcseconds and fail this assertion immediately.
TEST(Regrid, RegularWeightsAreTheSphericalBilinearParameters) {
  const double kRad = 0.0174532925199432955;
  const std::vector<double> lon = {0, 60, 120, 180, 240, 300};
  const std::vector<double> lat = {-45, -15, 15, 45};
  auto node_x = [&](int i, int j) {
    return std::cos(lat[j] * kRad) * std::cos(lon[i] * kRad);
  };
  auto node_y = [&](int i, int j) {
    return std::cos(lat[j] * kRad) * std::sin(lon[i] * kRad);
  };
  auto node_z = [&](int j) { return std::sin(lat[j] * kRad); };
  std::vector<double> fx(lon.size() * lat.size()), fy(fx.size()), fz(fx.size());
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 6; ++i) {
      fx[j * 6 + i] = node_x(i, j);
      fy[j * 6 + i] = node_y(i, j);
      fz[j * 6 + i] = node_z(j);
    }
  }
  // Target point falls inside a cell (neither lon nor lat on a node); a 60x30 deg cell is large enough that the two parameterizations differ clearly
  const std::vector<double> dlon = {83.0};
  const std::vector<double> dlat = {-28.0};
  const auto map =
      tiegcm::BuildBilinearMap(6, 4, RegularCoords(lon, lat, true),
                               RegularCoords(lon, lat, false), dlon, dlat);
  std::vector<double> ox(1), oy(1), oz(1);
  tiegcm::ApplyRegrid(map, 1, fx, ox);
  tiegcm::ApplyRegrid(map, 1, fy, oy);
  tiegcm::ApplyRegrid(map, 1, fz, oz);
  const double la = dlon[0] * kRad, phi = dlat[0] * kRad;
  const std::array<double, 3> dd = {std::cos(phi) * std::cos(la),
                                    std::cos(phi) * std::sin(la),
                                    std::sin(phi)};
  const std::array<double, 3> rr = {ox[0], oy[0], oz[0]};
  const double rn = std::sqrt(rr[0] * rr[0] + rr[1] * rr[1] + rr[2] * rr[2]);
  ASSERT_GT(rn, 0.0);
  std::array<double, 3> cross = {rr[1] / rn * dd[2] - rr[2] / rn * dd[1],
                                 rr[2] / rn * dd[0] - rr[0] / rn * dd[2],
                                 rr[0] / rn * dd[1] - rr[1] / rn * dd[0]};
  const double sin_angle = std::sqrt(cross[0] * cross[0] + cross[1] * cross[1] +
                                     cross[2] * cross[2]);
  EXPECT_LT(sin_angle, 1e-6) << "插值向量与目的点径向不共线：参数不是曲面的";
  // Surface lies inside the sphere: |P| < 1 (the bilinear surface is an inscribed approximation of the sphere).
  // The test cell spans 60x30 deg, so the bilinear surface sags significantly inside the sphere; only the direction aligns with the sphere.
  EXPECT_LT(rn, 1.0);
  EXPECT_GT(rn, 0.5);

  // Asserts "not planar fractions": pick the planar cell center (midway in both lon and lat between two nodes);
  // planar weighting gives fx = fy = 0.5, whereas surface parameters among four non-coplanar nodes on a sphere do not give 0.5.
  const auto mid = tiegcm::BuildBilinearMap(
      6, 4, RegularCoords(lon, lat, true), RegularCoords(lon, lat, false),
      std::vector<double>{90.0}, std::vector<double>{-30.0});
  EXPECT_NEAR(mid.fx[0], 0.5, 1e-9);
  EXPECT_GT(std::fabs(mid.fy[0] - 0.5), 1e-4)
      << "fy 还是平面的 0.5 ⇒ 曲面参数没生效";
}

TEST(Regrid, OutsideEdgeRowMixesRingAverageWithTheLocalLongitude) {
  // ESMF pads the source node grid with a "pole node" at +/-90 (whose value equals the ring average of the outermost latitude circle),
  // so out-of-range points blend the ring average by "(overshoot / distance from outermost circle to pole)" and interpolate the rest along their own longitude.
  // Choosing the target longitude at a source node puts the spherical surface parameters (s,t) at (0,1), so the interpolated part is
  // that node itself (on coarse cells t != 1; see §6.92 for the surface convention).
  const std::vector<double> lon = {0, 90, 180, 270};
  const std::vector<double> lat = {-45, 0, 45};
  const auto slon = RegularCoords(lon, lat, true);
  const auto slat = RegularCoords(lon, lat, false);
  const std::vector<double> field = {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3};
  const std::vector<double> dlon = {90};
  const std::vector<double> dlat = {60};  // Overshoots 45 deg by 1/3 of the half-cell to the pole
  const auto map = tiegcm::BuildBilinearMap(4, 3, slon, slat, dlon, dlat);
  EXPECT_EQ(map.pole_row[0], 2);
  EXPECT_NEAR(map.i0[0], 1, 1e-9);
  EXPECT_NEAR(map.fx[0], 0.0, 1e-8);  // Target longitude coincides with the cell's west node
  EXPECT_NEAR(map.fy[0], 1.0, 1e-8);  // Bilinear half takes the outermost latitude circle itself
  std::vector<double> out(1);
  tiegcm::ApplyRegrid(map, 1, field, out);
  // Ring average = (0+1+2+3)/4 = 1.5; interpolated part = node (lon 90, lat 45) = 1.
  EXPECT_NEAR(out[0], 1.0 + 0.5 * map.ring_w[0], 1e-12);
  // The ring-average blending share is the **degenerate-cell surface parameter**, not a linear latitude ratio: in this large 90x45 deg cell
  // the closed-form solution is t = 0.341018 (linear ratio gives 1/3); fixed 8-step Newton still differs by 6e-5, so we only bound
  // direction and magnitude rather than the last digits (on the real 2.5 deg grid it converges to 1e-16; see §6.97 comparison).
  EXPECT_GT(map.ring_w[0], 1.0 / 3.0);
  EXPECT_LT(map.ring_w[0], 0.342);
}

TEST(Regrid, AttachedEsmfWeightsReproduceTheSameValues) {
  // Production weights are inverted from the ESMF route. Here we feed **our own** analytic result as the "route" into
  // the same inversion pipeline, verifying the algebra and both column-index encodings: after inversion and apply, any source field
  // must match the analytic weights (to rounding error), while pole-ring-average points still take the analytic path.
  const std::vector<double> lon = {-180, -120, -60, 0, 60, 120};
  const std::vector<double> lat = {-60, -20, 20, 60};
  const auto slon = RegularCoords(lon, lat, true);
  const auto slat = RegularCoords(lon, lat, false);
  // Three target points: an interior point, a seam cell (i0 is the eastmost column, east neighbor wraps to column 0), and beyond the pole.
  const std::vector<double> dlon = {-90.0, 150.0, 30.0};
  const std::vector<double> dlat = {-30.0, 10.0, 75.0};
  tiegcm::RegridMap map =
      tiegcm::BuildBilinearMap(6, 4, slon, slat, dlon, dlat);
  ASSERT_EQ(map.pole_row[2], 3);  // 75N is beyond the northmost node 60

  const std::size_t npts = lon.size() * lat.size();
  auto moment = [&](int kind) {
    std::vector<double> f(npts, 0.0), m(dlon.size(), 0.0);
    for (std::size_t q = 0; q < npts; ++q) {
      const int j = static_cast<int>(q / lon.size());
      const int i = static_cast<int>(q % lon.size());
      switch (kind) {
        case 0:
          f[q] = 1.0;
          break;
        case 1:
          f[q] = double(i);
          break;
        case 2:
          f[q] = double(j);
          break;
        case 3:
          f[q] = double(i) * j;
          break;
        case 4:
          f[q] = double((i + 1) % 6);
          break;
        case 5:
          f[q] = double((i + 1) % 6) * j;
          break;
        case 6:
          f[q] = double(j) * j;
          break;
        case 7:
          f[q] = double(i) * i;
          break;
        case 8:
          f[q] = double((i + 1) % 6) * ((i + 1) % 6);
          break;
      }
    }
    tiegcm::ApplyRegrid(map, 1, f, m);
    return m;
  };
  const std::vector<double> m1 = moment(0), mia = moment(1), mj = moment(2),
                            mxa = moment(3), mib = moment(4), mxb = moment(5),
                            mj2 = moment(6), mc2a = moment(7), mc2b = moment(8);
  const int n_ok = tiegcm::AttachEsmfWeights(
      &map, tiegcm::WeightMoments{m1, mia, mib, mj, mxa, mxb, mj2, mc2a, mc2b});
  // The seam cell must also invert cleanly—the two column-index encodings exist specifically for it.
  EXPECT_EQ(n_ok, 2);
  EXPECT_TRUE(std::isfinite(map.esmf_w[0][0]));
  EXPECT_TRUE(std::isfinite(map.esmf_w[1][0]));
  EXPECT_TRUE(std::isnan(map.esmf_w[2][0]));

  std::vector<double> src(npts), before(dlon.size()), after(dlon.size());
  for (std::size_t q = 0; q < npts; ++q) {
    src[q] = std::sin(0.37 * double(q)) + 0.2 * double(q % 7);
  }
  tiegcm::ApplyRegrid(map, 1, src, after);
  const tiegcm::RegridMap analytic =
      tiegcm::BuildBilinearMap(6, 4, slon, slat, dlon, dlat);
  tiegcm::ApplyRegrid(analytic, 1, src, before);
  // Inverted weights and analytic weights produce the same value (the analytic map itself weights those four cells).
  for (std::size_t q = 0; q < dlon.size(); ++q) {
    EXPECT_NEAR(after[q], before[q], 1e-12 * (1.0 + std::fabs(before[q])))
        << "q=" << q;
  }
}

TEST(Regrid, CurvilinearCellRecoversTheBilinearParameter) {
  const int nlon = 2;
  const int nlat = 2;
  std::vector<double> slon = {0, 10, 2, 12};
  std::vector<double> slat = {0, 0, 10, 10};
  std::vector<double> field = {0, 1, 0, 0};
  const std::vector<double> dlon = {5, 0};
  const std::vector<double> dlat = {0, -5};
  const auto map = tiegcm::BuildBilinearMap(nlon, nlat, slon, slat, dlon, dlat);
  std::vector<double> out(2);
  tiegcm::ApplyRegrid(map, 1, field, out);
  EXPECT_NEAR(out[0], 0.5, 1e-8);
  EXPECT_NEAR(out[1], 0.5, 1e-8);
}

TEST(PrepareDynamoInputs, IdenticalGridsKeepConductivityAndExtendDownward) {
  constexpr int kNlon = 4;
  constexpr int kNlat = 3;
  constexpr int kNlev = 3;
  constexpr int kExtra = 2;
  const std::size_t ngeo = static_cast<std::size_t>(kNlon) * kNlat * kNlev;
  std::vector<double> un(ngeo, 100.0), vn(ngeo, 0.0), wn(ngeo, 0.0);
  std::vector<double> z(ngeo), ped(ngeo, 2.0), hall(ngeo, 0.0);
  std::vector<double> je1(ngeo, 0.0), je2(ngeo, 0.0);
  for (int j = 1; j <= kNlat; ++j) {
    for (int i = 1; i <= kNlon; ++i) {
      for (int k = 1; k <= kNlev; ++k) {
        z[((j - 1) * kNlon + (i - 1)) * kNlev + (k - 1)] = 1.0e7 * k;
      }
    }
  }
  const std::size_t nhor = static_cast<std::size_t>(kNlon) * kNlat;
  std::vector<double> dvec(nhor * 6, 0.0), ddd(nhor, 1.0), be3(nhor, 1.0e9);
  std::vector<double> alatm(nhor, 0.0), zb(nhor, 0.5), bmod(nhor, 1.0);
  for (std::size_t h = 0; h < nhor; ++h) {
    dvec[h * 6] = 1.0;
    dvec[h * 6 + 4] = 1.0;
  }
  const std::vector<double> lon = {-180, -90, 0, 90};
  const std::vector<double> lat = {-45, 0, 45};
  std::vector<double> mag_lon;
  std::vector<double> mag_lat;
  std::vector<double> dest_lon;
  std::vector<double> dest_lat;
  for (int j = 0; j < kNlat; ++j) {
    for (int i = 0; i < kNlon; ++i) {
      mag_lon.push_back(lon[i]);
      mag_lat.push_back(lat[j]);
      dest_lon.push_back(lon[i]);
      dest_lat.push_back(lat[j]);
    }
    mag_lon.push_back(lon[0]);
    mag_lat.push_back(lat[j]);
  }
  const auto map = tiegcm::MakeDynamoRegrid(
      kNlon, kNlat, kNlev, kExtra, kNlon, kNlat, kNlon, kNlat, lon, lat,
      mag_lon, mag_lat, dest_lon, dest_lat);
  ASSERT_TRUE(map.has_value()) << map.error();

  tiegcm::DynamoGeoColumns cols;
  cols.nlon = kNlon;
  cols.nlat = kNlat;
  cols.nlevp1 = kNlev;
  cols.nmlev_diff = kExtra;
  cols.un = un;
  cols.vn = vn;
  cols.wn = wn;
  cols.z = z;
  cols.ped = ped;
  cols.hall = hall;
  cols.je1 = je1;
  cols.je2 = je2;
  cols.dvec = dvec;
  cols.dddarr = ddd;
  cols.be3arr = be3;
  cols.alatm = alatm;
  cols.zb = zb;
  cols.bmod = bmod;
  const std::vector<double> ylatm = {-1.0, 0.0, 1.0};
  const std::vector<double> rcos = {1, 1, 1};
  const std::vector<double> dt1 = {0, 1, 0};
  cols.ylatm = ylatm;
  cols.rcos0s = rcos;
  cols.dt1dts = dt1;

  auto prepared = tiegcm::PrepareDynamoInputs(cols, *map);
  ASSERT_TRUE(prepared.has_value()) << prepared.error();
  const int nmlev = kNlev + kExtra;
  const auto at = [nmlev](int i, int j, int k) {
    return (static_cast<std::size_t>(j - 1) * (kNlon + 1) + (i - 1)) * nmlev +
           (k - 1);
  };
  EXPECT_NEAR(prepared->integrals.ped_mag[at(2, 2, kExtra + 1)], 2.0, 1e-12);
  const double half = 0.5 * (1.0e7 + 2.0e7);
  const double h0 = 9.0e6;
  const double r0 = 6.37122e8 + h0;
  const double r0or = r0 / (r0 + half - h0);
  const double adotv = 1.0e-2 * std::pow(r0or, 1.5) * 100.0;
  EXPECT_NEAR(prepared->integrals.adotv1_mag[at(2, 2, kExtra + 1)], adotv,
              std::abs(adotv) * 1e-12);
  EXPECT_NEAR(prepared->integrals.zpot_mag[at(2, 2, 1)], 90.0, 1e-9);
  EXPECT_NEAR(prepared->zpot_raw_km[at(2, 2, 1)], 90.0, 1e-9);
  EXPECT_GT(prepared->integrals.ped_mag[at(2, 2, 1)], 0.0);
  EXPECT_NEAR(prepared->integrals.sini_mag[(2 - 1) * (kNlon + 1) + (2 - 1)],
              0.5, 1e-12);
  const int jeq = 2;
  EXPECT_NEAR(prepared->integrals.ped_meq[(2 - 1) * nmlev + kExtra],
              prepared->integrals.ped_mag[at(2, jeq, kExtra + 1)], 1e-12);
}
