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

// 地图的参数必须是「过四个源结点单位向量的双线性曲面」的参数，而不是经纬度平面里的
// 线性分数——这是 §6.91 用 ESMF 的权重全网格拟合出来的结论（平面的差到 2.8e-3 个格子，
// 换曲面后与 ESMF 对齐到 1e-8）。判据不循环：把三个笛卡尔坐标场各自插值，得到的向量
// 必须与目的点的单位向量**共线**（曲面参数的定义就是 P(s,t) ∥ D）；平面分数给的方向
// 偏出去几十角秒，这条断言当场就红。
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
  // 目的点落在单元内部（经、纬都不在结点上），单元 60°×30° 足够大，两种参数法差别明显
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
  // 曲面在球内：|P| < 1（双线性曲面是球面的内接近似）
  // 测试用的格子有 60°×30°，双线性曲面在球内的凹陷因此很大；只有方向该对齐球面。
  EXPECT_LT(rn, 1.0);
  EXPECT_GT(rn, 0.5);

  // 这条断言「不是平面分数」：取一个平面意义上的单元中心点（经、纬都在两结点正中），
  // 平面加权会给出 fx = fy = 0.5，而曲面参数在球面上不共面的四结点之间不是 0.5。
  const auto mid = tiegcm::BuildBilinearMap(
      6, 4, RegularCoords(lon, lat, true), RegularCoords(lon, lat, false),
      std::vector<double>{90.0}, std::vector<double>{-30.0});
  EXPECT_NEAR(mid.fx[0], 0.5, 1e-9);
  EXPECT_GT(std::fabs(mid.fy[0] - 0.5), 1e-4)
      << "fy 还是平面的 0.5 ⇒ 曲面参数没生效";
}

TEST(Regrid, OutsideEdgeRowMixesRingAverageWithTheLocalLongitude) {
  // ESMF 把源结点网格在 ±90 各补一个「极点结点」（其值=最外纬圈的整圈平均），于是
  // 越界的点按「越出量 / 最外纬圈到极点的距离」混整圈平均，其余按自己的经度插值。
  // 目的点取源结点所在的经度，球面曲面参数 (s,t) 恰好落在 (0,1) 上，插值部分就是
  // 那个结点本身（粗格子上 t 不等于 1，见 §6.92 的曲面口径）。
  const std::vector<double> lon = {0, 90, 180, 270};
  const std::vector<double> lat = {-45, 0, 45};
  const auto slon = RegularCoords(lon, lat, true);
  const auto slat = RegularCoords(lon, lat, false);
  const std::vector<double> field = {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3};
  const std::vector<double> dlon = {90};
  const std::vector<double> dlat = {60};  // 越过 45° 达「到极点那半格」的 1/3
  const auto map = tiegcm::BuildBilinearMap(4, 3, slon, slat, dlon, dlat);
  EXPECT_EQ(map.pole_row[0], 2);
  EXPECT_NEAR(map.i0[0], 1, 1e-9);
  EXPECT_NEAR(map.fx[0], 0.0, 1e-8);  // 目的点经度正好是这一格的西结点
  EXPECT_NEAR(map.fy[0], 1.0, 1e-8);  // 双线性那半取最外纬圈本身
  std::vector<double> out(1);
  tiegcm::ApplyRegrid(map, 1, field, out);
  // 整圈平均 = (0+1+2+3)/4 = 1.5；插值部分 = 结点 (lon 90, lat 45) = 1。
  EXPECT_NEAR(out[0], 1.0 + 0.5 * map.ring_w[0], 1e-12);
  // 混入整圈平均的份额是**退化格的曲面参数**而不是纬度的线性比：这个 90°×45° 的大格
  // 里闭式解是 t = 0.341018（线性比给 1/3）；固定 8 步牛顿还差 6e-5，所以这里只卡
  // 方向与量级，不卡末位（真实网格 2.5° 下它收敛到 1e-16，见 §6.97 的对照）。
  EXPECT_GT(map.ring_w[0], 1.0 / 3.0);
  EXPECT_LT(map.ring_w[0], 0.342);
}

TEST(Regrid, AttachedEsmfWeightsReproduceTheSameValues) {
  // 生产路径的权重是从 ESMF 路由反解出来的。这里把**自己的**解析结果当「路由」喂进
  // 同一条反解管线，验的是代数与两套列号编码：反解后再 apply，任何源场的结果都得和
  // 解析权重一致（差到舍入级），极点环平均那些点仍然走解析。
  const std::vector<double> lon = {-180, -120, -60, 0, 60, 120};
  const std::vector<double> lat = {-60, -20, 20, 60};
  const auto slon = RegularCoords(lon, lat, true);
  const auto slat = RegularCoords(lon, lat, false);
  // 三个目的点：普通内点、接缝那一格（i0 是最东一列，东邻回绕到第 0 列）、极点外。
  const std::vector<double> dlon = {-90.0, 150.0, 30.0};
  const std::vector<double> dlat = {-30.0, 10.0, 75.0};
  tiegcm::RegridMap map =
      tiegcm::BuildBilinearMap(6, 4, slon, slat, dlon, dlat);
  ASSERT_EQ(map.pole_row[2], 3);  // 75N 越过最北结点 60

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
  // 接缝那一格必须也反解成功——两套列号编码就是为它准备的。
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
  // 反解权重与解析权重给出同一个数（解析地图本身就是按这四格加权的）。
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
