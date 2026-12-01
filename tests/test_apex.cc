// apex Fortran backend: dipole pole position, field magnitude range, inclination,
// q2g round-trip, and injection of external IGRF coefficient tables (hardcoded vs
// injected table).
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "apex.h"
#include "apex_math.h"
#include "igrf.h"
#include "test_data.h"

extern "C" {
void tiegcm_apex_dypol(double date, double* colat, double* elon, double* vp);
void tiegcm_apex_sunloc(int iyr, int iday, double secs, double* sbsllat,
                        double* sbsllon, double* xmlon);
void tiegcm_apex_set_cofrm(const double* gb, const double* gv, int ncoef);
}

namespace {

using tiegcm::testing::kRtd;

// One-day run apex config: nlat=72 -> nlatp1=73; nlon=144 -> nlonp2=146.
// Altitude levels 90/170 km, evaluation point alt=hr=hs=130 km, date=2002+81/366.
class ApexFortranBackendTest : public ::testing::Test {
 protected:
  void SetUp() override {
    gplat_.resize(nlatp1_);
    const double dellat = 180.0 / (nlatp1_ - 1);
    for (int j = 0; j < nlatp1_; ++j) {
      gplat_[j] = j * dellat - 90.0;
    }
    gplon_.resize(nlonp2_);
    const double dellon = 360.0 / (nlonp2_ - 2);
    for (int i = 0; i < nlonp2_; ++i) {
      gplon_[i] = (i - 0.5) * dellon - 180.0;
    }
    gpalt_ = {90.0, 170.0};

    ASSERT_EQ(apex_.Setup(date_, gplat_, gplon_, gpalt_), 0)
        << "apex_mka 失败，后续磁场断言无意义";
  }

  tiegcm::ApexFortranBackend apex_;
  double date_ = 2002.0 + 81.0 / 366.0;
  int nlatp1_ = 73;
  int nlonp2_ = 146;
  double alt_ = 130.0;  // hs = 1.3e7 cm
  std::vector<double> gplat_;
  std::vector<double> gplon_;
  std::vector<double> gpalt_;
};

// Summary statistics for pointwise magnetic field scan.
struct FieldSummary {
  double bmin = std::numeric_limits<double>::infinity();
  double bmax = -std::numeric_limits<double>::infinity();
  double dip_absmin = std::numeric_limits<double>::infinity();
  double dip_absmax = -std::numeric_limits<double>::infinity();
  double xlatm_min = std::numeric_limits<double>::infinity();
  double xlatm_max = -std::numeric_limits<double>::infinity();
  double b_equator = 0.0;  // Geographic equator (j=nlatp1/2, i=0)
  double b_pole = 0.0;     // Geographic north pole (j=nlatp1-1, i=0)
  int mall_failures = 0;
  int non_positive_bmod = 0;
  int out_of_range_xlatm = 0;
};

FieldSummary ScanField(tiegcm::ApexFortranBackend& apex,
                       const std::vector<double>& gplat,
                       const std::vector<double>& gplon, double alt) {
  FieldSummary s;
  const double hr = alt;
  for (int j = 0; j < static_cast<int>(gplat.size()); ++j) {
    for (int i = 0; i < static_cast<int>(gplon.size()); ++i) {
      int ier = 0;
      const tiegcm::ApexPoint p = apex.Mall(gplat[j], gplon[i], alt, hr, &ier);
      if (ier != 0) {
        ++s.mall_failures;
        continue;
      }
      const double bmod = p.bmag * 1.0e-5;  // nT -> Gauss
      if (!std::isfinite(bmod) || !(bmod > 0.0)) ++s.non_positive_bmod;
      s.bmin = std::min(s.bmin, bmod);
      s.bmax = std::max(s.bmax, bmod);

      const double xb = p.b[1] * 1.0e-5;   // north
      const double yb = p.b[0] * 1.0e-5;   // east
      const double zb = -p.b[2] * 1.0e-5;  // down
      const double dip = std::atan2(zb, std::hypot(xb, yb)) * kRtd;
      s.dip_absmin = std::min(s.dip_absmin, std::fabs(dip));
      s.dip_absmax = std::max(s.dip_absmax, std::fabs(dip));

      if (!(p.xlatm >= -90.0 && p.xlatm <= 90.0) || !std::isfinite(p.xlatm)) {
        ++s.out_of_range_xlatm;
      }
      s.xlatm_min = std::min(s.xlatm_min, p.xlatm);
      s.xlatm_max = std::max(s.xlatm_max, p.xlatm);

      if (j == static_cast<int>(gplat.size()) / 2 && i == 0) s.b_equator = bmod;
      if (j == static_cast<int>(gplat.size()) - 1 && i == 0) s.b_pole = bmod;
    }
  }
  return s;
}

}  // namespace

TEST_F(ApexFortranBackendTest, SetupSucceeds) {
  SUCCEED();  // Assertions are in SetUp; Setup failure fails the entire fixture.
}

TEST_F(ApexFortranBackendTest, DipolePoleMatches2002Epoch) {
  // Geomagnetic dipole north pole: ~79.7°N, 71.8°W in 2002 -> colat≈10.3°, elon≈288°E.
  const tiegcm::DipolePole pole = apex_.Pole(date_);
  EXPECT_GT(pole.colat, 8.0);
  EXPECT_LT(pole.colat, 13.0);
  EXPECT_GT(pole.vp, 0.0);
  EXPECT_TRUE(std::isfinite(pole.vp)) << "偶极电位幅值 vp 非有限";

  const double elon = std::fmod(pole.elon + 720.0, 360.0);
  EXPECT_GT(elon, 270.0) << "偶极东经 elon=" << pole.elon;
  EXPECT_LT(elon, 300.0) << "偶极东经 elon=" << pole.elon;
}

TEST_F(ApexFortranBackendTest, FieldMagnitudeRangesAndPoleExceedsEquator) {
  const FieldSummary s = ScanField(apex_, gplat_, gplon_, alt_);
  EXPECT_EQ(s.mall_failures, 0) << "apex_mall 有返回非零 ier 的点";
  EXPECT_EQ(s.non_positive_bmod, 0) << "bmod 存在非正或非有限的点";

  // At 130 km, |B| is ~0.2 (equator) .. 0.55 (polar) Gauss.
  EXPECT_GT(s.bmin, 0.15) << "bmod 最小值 " << s.bmin;
  EXPECT_LT(s.bmax, 0.75) << "bmod 最大值 " << s.bmax;
  EXPECT_GT(s.b_pole, 1.5 * s.b_equator)
      << "极区磁场未显著强于赤道: eq=" << s.b_equator << " pole=" << s.b_pole;
}

TEST_F(ApexFortranBackendTest, InclinationAndModifiedApexLatitudeArePhysical) {
  const FieldSummary s = ScanField(apex_, gplat_, gplon_, alt_);
  ASSERT_EQ(s.mall_failures, 0);

  // Dip angle near 0 at magnetic equator, near ±90 in polar regions.
  EXPECT_LT(s.dip_absmin, 15.0) << "最小 |倾角| 未接近磁赤道";
  EXPECT_GT(s.dip_absmax, 75.0) << "最大 |倾角| 未接近极区";

  EXPECT_EQ(s.out_of_range_xlatm, 0) << "modified apex 纬度越界";
  EXPECT_LE(s.xlatm_min, s.xlatm_max);
}

// q2g <-> mall round-trip: quasi-dipole -> geodetic -> quasi-dipole should return to origin.
TEST_F(ApexFortranBackendTest, Q2gRoundTripRecoversQuasiDipoleCoordinates) {
  double rt_lat = 0.0;
  double rt_lon = 0.0;
  for (const double qdlat : {-60.0, -30.0, 0.0, 30.0, 60.0}) {
    for (const double qdlon : {-90.0, 0.0, 90.0, 180.0}) {
      const tiegcm::GeoPoint g = apex_.Q2g(qdlat, qdlon, alt_);
      ASSERT_EQ(g.ier, 0) << "apex_q2g 失败 @qdlat=" << qdlat;
      int ier2 = 0;
      const tiegcm::ApexPoint p =
          apex_.Mall(g.gdlat_deg, g.gdlon_deg, alt_, alt_, &ier2);
      ASSERT_EQ(ier2, 0) << "往返 apex_mall 失败 @qdlat=" << qdlat;

      rt_lat = std::max(rt_lat, std::fabs(p.xlatqd - qdlat));
      const double dlon = std::fmod(p.alon - qdlon + 540.0, 360.0) - 180.0;
      rt_lon = std::max(rt_lon, std::fabs(dlon));
    }
  }
  EXPECT_LT(rt_lat, 0.2) << "q2g 往返纬度误差过大";
  EXPECT_LT(rt_lon, 0.2) << "q2g 往返经度误差过大";
}

namespace {

// Flattened |B| (nT) over the full geographic grid in j, i order to compare injected vs hardcoded paths.
std::vector<double> SweepFieldMagnitude(tiegcm::ApexFortranBackend& apex,
                                        const std::vector<double>& gplat,
                                        const std::vector<double>& gplon,
                                        double alt) {
  std::vector<double> out;
  out.reserve(gplat.size() * gplon.size());
  for (const double lat : gplat) {
    for (const double lon : gplon) {
      int ier = 0;
      out.push_back(apex.Mall(lat, lon, alt, alt, &ier).bmag);
    }
  }
  return out;
}

// Pointwise max |Δ| (nT) between the two paths.
double MaxDifference(const std::vector<double>& a,
                     const std::vector<double>& b) {
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::abs(a[i] - b[i]));
  }
  return worst;
}

}  // namespace

// Inject external IGRF coefficient table: for 2002, apex's hardcoded table has
// the same precision as the official file, so the default path (pinned file)
// and explicit fallback to the hardcoded table should produce nearly identical fields.
TEST_F(ApexFortranBackendTest, InjectedIgrfTableReproducesBuiltinField) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();

  apex_.UseApexBuiltinTable();
  ASSERT_EQ(apex_.Setup(date_, gplat_, gplon_, gpalt_), 0);
  const std::vector<double> builtin =
      SweepFieldMagnitude(apex_, gplat_, gplon_, alt_);

  apex_.UseIgrfTable(std::move(*table));
  ASSERT_EQ(apex_.Setup(date_, gplat_, gplon_, gpalt_), 0);
  EXPECT_TRUE(apex_.note().empty()) << apex_.note();
  const std::vector<double> injected =
      SweepFieldMagnitude(apex_, gplat_, gplon_, alt_);

  EXPECT_LT(MaxDifference(builtin, injected), 1.0e-6)
      << date_ << " 年注入路径与写死表不应有可辨差异";
}

// Without configuration, the backend defaults to the official coefficient file
// pinned in the repo (not the hardcoded table in apex.F90). Verified via `note`:
// only the injected path populates it; the hardcoded path always leaves it empty.
TEST_F(ApexFortranBackendTest, DefaultUsesPinnedIgrfCoeffsFile) {
  tiegcm::ApexFortranBackend fresh;
  ASSERT_EQ(fresh.Setup(2031.0, gplat_, gplon_, gpalt_), 0);
  EXPECT_NE(fresh.note().find("适用区间"), std::string::npos) << fresh.note();
}

TEST_F(ApexFortranBackendTest, InjectedIgrfTableCoversYearsBeyondApexTable) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();

  // 2025.5 is past the last epoch: injected path linearly extrapolates using secular variation and emits a note.
  apex_.UseIgrfTable(*table);
  ASSERT_EQ(apex_.Setup(2025.5, gplat_, gplon_, gpalt_), 0);
  EXPECT_NE(apex_.note().find("外推"), std::string::npos) << apex_.note();
  const std::vector<double> injected =
      SweepFieldMagnitude(apex_, gplat_, gplon_, alt_);

  // Difference from hardcoded table should only come from apex 2020-column
  // precision (0.01 nT official vs 0.1 nT in apex); using an outdated generation
  // (e.g., IGRF-13 2020 preliminary values) would differ by tens of nT.
  apex_.UseApexBuiltinTable();
  ASSERT_EQ(apex_.Setup(2025.5, gplat_, gplon_, gpalt_), 0);
  EXPECT_TRUE(apex_.note().empty()) << apex_.note();
  EXPECT_LT(
      MaxDifference(injected, SweepFieldMagnitude(apex_, gplat_, gplon_, alt_)),
      1.0)
      << "2025.5 两条路径的场差应在 apex 抄录精度之内";

  // Year 1899 is outside coefficient coverage: Setup reports an error with reason
  // rather than calling STOP directly inside cofrm as in original Fortran.
  apex_.UseIgrfTable(*table);
  EXPECT_EQ(apex_.Setup(1899.0, gplat_, gplon_, gpalt_), -1);
  EXPECT_NE(apex_.note().find("早于"), std::string::npos) << apex_.note();
  apex_.UseApexBuiltinTable();
}

// Apex-A differential check: C++ DipolePole / SubsolarPoint / SoloGmlon vs bind
// (using the same gb/gv computed by C++ IgrfTable, matching the production
// path; cube level matches run_model.cc Setup). Epochs cover 1990/2002/2016/
// 2021/2029, including leap day and year-end times. Gate starts as bitwise and
// relaxes to small ULP per project convention if needed (see doc 20 §6.xx).
TEST(ApexMath, DipolePoleMatchesFortranBind) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();
  for (double date :
       {1990.0, 2000.5, 2002.0 + 80.0 / 365.25, 2016.0, 2021.3, 2029.9}) {
    auto coefs = tiegcm::ApexCoefficients(*table, date);
    ASSERT_TRUE(coefs.has_value()) << coefs.error() << " date=" << date;
    tiegcm_apex_set_cofrm(coefs->gb.data(), coefs->gv.data(),
                          tiegcm::kApexCoefSize);
    double f_colat = 0.0, f_elon = 0.0, f_vp = 0.0;
    tiegcm_apex_dypol(date, &f_colat, &f_elon, &f_vp);
    const tiegcm::DipolePole ours =
        tiegcm::DipolePoleFromGb(coefs->gb[1], coefs->gb[2], coefs->gb[3]);
    EXPECT_DOUBLE_EQ(ours.colat, f_colat) << date;
    EXPECT_DOUBLE_EQ(ours.elon, f_elon) << date;
    EXPECT_DOUBLE_EQ(ours.vp, f_vp) << date;
  }
}

TEST(ApexMath, SunlocMatchesFortranBind) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();
  const int cases[][3] = {{2002, 80, 0},     {2002, 80, 43200},
                          {2000, 60, 86399}, {2000, 366, 43200},
                          {1990, 1, 0},      {2029, 365, 86399}};
  for (const auto& c : cases) {
    const int year = c[0];
    const int day = c[1];
    const double secs = static_cast<double>(c[2]);
    // Replicate bind's internal date conversion verbatim (float() is double in
    // this build) so both sides pass the exact same date to IgrfTable::Sample.
    const int ih = static_cast<int>(secs / 3600.0);
    const int im = static_cast<int>((secs - ih * 3600.0) / 60.0);
    const double se = secs - ih * 3600.0 - im * 60.0;
    const double date = year + day / 365.0 + ih / 24.0 / 365.0 +
                        im / 60.0 / 24.0 / 365.0 +
                        se / 60.0 / 60.0 / 24.0 / 365.0;
    auto coefs = tiegcm::ApexCoefficients(*table, date);
    ASSERT_TRUE(coefs.has_value()) << coefs.error() << " " << year << day;
    tiegcm_apex_set_cofrm(coefs->gb.data(), coefs->gv.data(),
                          tiegcm::kApexCoefSize);
    double f_lat = 0.0, f_lon = 0.0, f_mlon = 0.0;
    tiegcm_apex_sunloc(year, day, secs, &f_lat, &f_lon, &f_mlon);
    auto sun = tiegcm::SubsolarPointAt(year, day, ih, im, se);
    ASSERT_TRUE(sun.has_value()) << sun.error() << " " << year << day;
    const tiegcm::DipolePole pole =
        tiegcm::DipolePoleFromGb(coefs->gb[1], coefs->gb[2], coefs->gb[3]);
    const double mlon =
        tiegcm::SoloGmlon(sun->lat_deg, sun->lon_deg, pole.colat, pole.elon);
    EXPECT_DOUBLE_EQ(sun->lat_deg, f_lat) << year << " " << day;
    EXPECT_DOUBLE_EQ(sun->lon_deg, f_lon) << year << " " << day;
    EXPECT_DOUBLE_EQ(mlon, f_mlon) << year << " " << day;
  }
}

extern "C" {
void t_unit_feldg(int iflag, double a, double b, double c, double* bn,
                  double* be, double* bd, double* babs);
void t_unit_dipapx(double gdlat, double gdlon, double alt, double bn, double be,
                   double bd, double* a, double* alon);
void t_unit_convrt(int iflag, double* a, double* b, double* c, double* d);
void t_unit_gd2cart(double* gdlat, double glon, double* alt, double* x,
                    double* y, double* z);
void t_unit_set_coefs(const double* gb, const double* gv, int ncoef);
void t_unit_set_dipole(double colat, double elon);
void t_unit_itrace(const double* y_in, const double* b_in, double bb,
                   double sgn, double ds, int nstp, const double* yapx_in,
                   const double* yp_in, double* y_out, double* yapx_out,
                   double* yp_out, int* iapx);
void t_unit_fndapx(const double* yapx_in, double alt, double zmag, double colat,
                   double elon, double* a, double* alat, double* alon);
}

namespace {

std::array<double, tiegcm::kApexCoefSize> TestGbGv(double date, bool use_gv) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  EXPECT_TRUE(table.has_value()) << table.error();
  auto coefs = tiegcm::ApexCoefficients(*table, date);
  EXPECT_TRUE(coefs.has_value()) << coefs.error() << date;
  t_unit_set_coefs(coefs->gb.data(), coefs->gv.data(), tiegcm::kApexCoefSize);
  return use_gv ? coefs->gv : coefs->gb;
}

}  // namespace

// All three feldg iflag modes match bind bitwise (gb/gv injected via C++
// IgrfTable::ApexCoefficients, matching the production path; iflag=3 uses gv
// and returns potential in place of babs).
TEST(ApexMath, FeldgMatchesFortranBind) {
  const std::array<double, tiegcm::kApexCoefSize> gb = TestGbGv(2002.5, false);
  const std::array<double, tiegcm::kApexCoefSize> gv = TestGbGv(2002.5, true);
  const double gdlat[] = {40.0, -30.0, 80.0, 0.0};
  const double gdlon[] = {-100.0, 200.0, 0.0, 45.0};
  const double alt[] = {300.0, 1000.0, 130.0, 20000.0};
  for (int k = 0; k < 4; ++k) {
    double f_bn = 0, f_be = 0, f_bd = 0, f_babs = 0;
    t_unit_feldg(1, gdlat[k], gdlon[k], alt[k], &f_bn, &f_be, &f_bd, &f_babs);
    const tiegcm::GeoField ours =
        tiegcm::IgrfGeodetic(gdlat[k], gdlon[k], alt[k], gb);
    EXPECT_DOUBLE_EQ(ours.north, f_bn) << k;
    EXPECT_DOUBLE_EQ(ours.east, f_be) << k;
    EXPECT_DOUBLE_EQ(ours.down, f_bd) << k;
    EXPECT_DOUBLE_EQ(ours.magnitude, f_babs) << k;
  }
  const double cart[][3] = {
      {1.05, 0.1, 0.2}, {0.5, -0.5, 1.1}, {2.0, 0.0, 0.0}};
  for (const auto& p : cart) {
    double f_bx = 0, f_by = 0, f_bz = 0, f_babs = 0;
    t_unit_feldg(2, p[0], p[1], p[2], &f_bx, &f_by, &f_bz, &f_babs);
    const tiegcm::CartField ours = tiegcm::IgrfCartesian(p[0], p[1], p[2], gb);
    EXPECT_DOUBLE_EQ(ours.x, f_bx);
    EXPECT_DOUBLE_EQ(ours.y, f_by);
    EXPECT_DOUBLE_EQ(ours.z, f_bz);
    EXPECT_DOUBLE_EQ(ours.magnitude, f_babs);
    double f_pot = 0, f_d1 = 0, f_d2 = 0, f_d3 = 0;
    t_unit_feldg(3, p[0], p[1], p[2], &f_d1, &f_d2, &f_d3, &f_pot);
    EXPECT_DOUBLE_EQ(tiegcm::IgrfPotential(p[0], p[1], p[2], gv), f_pot);
  }
}

// dipapx matches bind bitwise (including the bhor==0 early-return branch).
TEST(ApexMath, DipApexMatchesFortranBind) {
  t_unit_set_dipole(15.0, 288.0);
  const tiegcm::ApexDipoleGeometry dipole =
      tiegcm::MakeDipoleGeometry(tiegcm::DipolePole{15.0, 288.0, 0.0});
  const double cases[][6] = {{40.0, -100.0, 300.0, 20000.0, 5000.0, 40000.0},
                             {-30.0, 200.0, 1000.0, -15000.0, 8000.0, -60000.0},
                             {80.0, 0.0, 130.0, 50000.0, -3000.0, 10000.0},
                             {0.0, 45.0, 20000.0, 0.0, 0.0, 30000.0}};
  for (const auto& c : cases) {
    double f_a = 0, f_alon = 0;
    t_unit_dipapx(c[0], c[1], c[2], c[3], c[4], c[5], &f_a, &f_alon);
    const tiegcm::DipoleApexApprox ours =
        tiegcm::DipoleApex(c[0], c[1], c[2], c[3], c[4], c[5], dipole);
    EXPECT_DOUBLE_EQ(ours.a, f_a);
    EXPECT_DOUBLE_EQ(ours.alon, f_alon);
  }
}

// convrt/gd2cart match bind bitwise, plus iflag=1->3 round-trip.
TEST(ApexMath, ConvrtMatchesFortranBind) {
  const double lats[] = {40.0, -75.0, 0.0, 89.0, 60.0};
  const double alts[] = {300.0, 100.0, 0.0, 500.0, 20000.0};
  for (int k = 0; k < 5; ++k) {
    double f_rho = 0, f_z = 0, f_gdlat = 40.0, f_alt = 300.0;
    double a = lats[k], b = alts[k], c = 0.0, d = 0.0;
    t_unit_convrt(1, &a, &b, &c, &d);
    f_rho = c;
    f_z = d;
    const tiegcm::CylindricalPoint ours =
        tiegcm::GeodeticToCylindrical(lats[k], alts[k]);
    EXPECT_DOUBLE_EQ(ours.rho_km, f_rho) << k;
    EXPECT_DOUBLE_EQ(ours.z_km, f_z) << k;
    double g1 = lats[k], g2 = alts[k], g3 = 0.0, g4 = 0.0;
    t_unit_convrt(2, &g1, &g2, &g3, &g4);
    const tiegcm::GeocentricPoint geo =
        tiegcm::GeodeticToGeocentric(lats[k], alts[k]);
    EXPECT_DOUBLE_EQ(geo.glat_deg, g3) << k;
    EXPECT_DOUBLE_EQ(geo.r_km, g4) << k;
    double r1 = 0.0, r2 = 0.0, r3 = f_rho, r4 = f_z;
    t_unit_convrt(3, &r1, &r2, &r3, &r4);
    const tiegcm::GeodeticPoint back =
        tiegcm::CylindricalToGeodetic(f_rho, f_z);
    EXPECT_DOUBLE_EQ(back.gdlat_deg, r1) << k;
    EXPECT_DOUBLE_EQ(back.alt_km, r2) << k;
    // Round-trip returns to starting point (1e-9 deg / 1e-6 km; weaker than bitwise, stronger than physical).
    EXPECT_NEAR(back.gdlat_deg, lats[k], 1.0e-9);
    EXPECT_NEAR(back.alt_km, alts[k], 1.0e-6);
    double fx = 0, fy = 0, fz = 0;
    double glat = lats[k], galt = alts[k];
    t_unit_gd2cart(&glat, 30.0, &galt, &fx, &fy, &fz);
    double cx = 0, cy = 0, cz = 0;
    tiegcm::GeoToCartesian(lats[k], 30.0, alts[k], &cx, &cy, &cz);
    EXPECT_DOUBLE_EQ(cx, fx) << k;
    EXPECT_DOUBLE_EQ(cy, fy) << k;
    EXPECT_DOUBLE_EQ(cz, fz) << k;
  }
}

// fint is quadratic interpolation: reproduces a quadratic through 3 points at the nodes and matches analytical value at 0.5.
TEST(ApexMath, QuadInterpMatchesQuadratic) {
  // Through (0,1),(1,3),(2,2): at x=0.5, 0.375 + 2.25 - 0.25 = 2.375.
  EXPECT_DOUBLE_EQ(tiegcm::QuadInterp(0.0, 1.0, 2.0, 1.0, 3.0, 2.0, 0.5),
                   2.375);
  EXPECT_DOUBLE_EQ(tiegcm::QuadInterp(0.0, 1.0, 2.0, 1.0, 3.0, 2.0, 0.0), 1.0);
  EXPECT_DOUBLE_EQ(tiegcm::QuadInterp(0.0, 1.0, 2.0, 1.0, 3.0, 2.0, 1.0), 3.0);
  EXPECT_DOUBLE_EQ(tiegcm::QuadInterp(0.0, 1.0, 2.0, 1.0, 3.0, 2.0, 2.0), 2.0);
}

// itrace Adams stepper: pointwise comparison against bind. To isolate the
// stepper itself, each step's field is computed via Fortran feldg(iflag=2) and
// fed identically to both sides (field evaluation is excluded from comparison).
TEST(ApexMath, ItraceStepMatchesFortranBind) {
  const std::array<double, tiegcm::kApexCoefSize> gb = TestGbGv(2002.5, false);
  // Start point: computed once via C++ GeoToCartesian (already verified bitwise) and shared.
  double x0 = 0.0, y0 = 0.0, z0 = 0.0;
  tiegcm::GeoToCartesian(50.0, 0.0, 400.0, &x0, &y0, &z0);
  // sgn follows linapx convention: direction set by zmag from iflag=1 at start point.
  double sx = 0, sy = 0, sz = 0, sb = 0;
  t_unit_feldg(1, 50.0, 0.0, 400.0, &sx, &sy, &sz, &sb);
  const double sgn = (sz <= 0.0) ? 1.0 : -1.0;
  tiegcm::TracerState state;
  state.y[0] = x0;
  state.y[1] = y0;
  state.y[2] = z0;
  state.sgn = sgn;
  state.ds = 30.0;
  double fy[3] = {x0, y0, z0};
  double fyp[3] = {0.0, 0.0, 0.0};
  double fyapx[9] = {0.0};
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  for (int step = 1; step <= 10; ++step) {
    double bx = 0, by = 0, bz = 0, bb = 0;
    t_unit_feldg(2, fy[0] / 6371.2, fy[1] / 6371.2, fy[2] / 6371.2, &bx, &by,
                 &bz, &bb);
    state.bx = bx;
    state.by = by;
    state.bz = bz;
    state.bb = bb;
    state.nstp = step;
    const int ours = tiegcm::ItraceStep(&state);
    double oy[3] = {0, 0, 0}, oyapx[9] = {0}, oyp[3] = {0};
    int fstep = 0;
    const double fb[3] = {bx, by, bz};
    t_unit_itrace(fy, fb, bb, sgn, 30.0, step, fyapx, fyp, oy, oyapx, oyp,
                  &fstep);
    EXPECT_EQ(ours, fstep) << "step " << step;
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(bits(state.y[i]), bits(oy[i])) << "step " << step;
      EXPECT_EQ(bits(state.yp[i]), bits(oyp[i])) << "step " << step;
      for (int j = 0; j < 3; ++j) {
        EXPECT_EQ(bits(state.yapx[i][j]), bits(oyapx[i * 3 + j]))
            << "step " << step;
      }
    }
    fy[0] = oy[0];
    fy[1] = oy[1];
    fy[2] = oy[2];
    for (int i = 0; i < 9; ++i) fyapx[i] = oyapx[i];
    for (int i = 0; i < 3; ++i) fyp[i] = oyp[i];
    if (ours == 2) break;
  }
}

// fndapx: locate apex from a 3-point tracing arc. yapx is traced live by the
// itrace driver above (~10 steps, guaranteed to cross the apex) so the input is
// a real arc rather than synthetic points; alt/zmag come from the start point.
TEST(ApexMath, FindApexMatchesFortranBind) {
  const std::array<double, tiegcm::kApexCoefSize> gb = TestGbGv(2002.5, false);
  double x0 = 0.0, y0 = 0.0, z0 = 0.0;
  tiegcm::GeoToCartesian(50.0, 0.0, 400.0, &x0, &y0, &z0);
  double sx = 0, sy = 0, sz = 0, sb = 0;
  t_unit_feldg(1, 50.0, 0.0, 400.0, &sx, &sy, &sz, &sb);
  const double sgn = (sz <= 0.0) ? 1.0 : -1.0;
  tiegcm::TracerState state;
  state.y[0] = x0;
  state.y[1] = y0;
  state.y[2] = z0;
  state.sgn = sgn;
  // Use a large step size so the apex is crossed within 200 steps (same order
  // as linapx's .06*r/cgml2-370; we only need both sides on the same arc, not
  // the physically optimal step size).
  state.ds = 100.0;
  double fy[3] = {x0, y0, z0};
  double fyp[3] = {0.0, 0.0, 0.0};
  double fyapx[9] = {0.0};
  int crossed = 0;
  for (int step = 1; step <= 200; ++step) {
    double bx = 0, by = 0, bz = 0, bb = 0;
    t_unit_feldg(2, fy[0] / 6371.2, fy[1] / 6371.2, fy[2] / 6371.2, &bx, &by,
                 &bz, &bb);
    state.bx = bx;
    state.by = by;
    state.bz = bz;
    state.bb = bb;
    state.nstp = step;
    const int ours = tiegcm::ItraceStep(&state);
    double oy[3] = {0, 0, 0}, oyapx[9] = {0}, oyp[3] = {0};
    int fstep = 0;
    const double fb[3] = {bx, by, bz};
    t_unit_itrace(fy, fb, bb, sgn, 100.0, step, fyapx, fyp, oy, oyapx, oyp,
                  &fstep);
    ASSERT_EQ(ours, fstep);
    fy[0] = oy[0];
    fy[1] = oy[1];
    fy[2] = oy[2];
    for (int i = 0; i < 9; ++i) fyapx[i] = oyapx[i];
    for (int i = 0; i < 3; ++i) fyp[i] = oyp[i];
    if (ours == 2) {
      crossed = step;
      break;
    }
  }
  ASSERT_GT(crossed, 0) << "200 步内没越过 apex，测试输入不物理";
  // Fortran yapx must match C++ final yapx (verified bitwise above); pass C++'s
  // copy directly to bind so any 1-ULP divergence in itrace is amplified in
  // fndapx. Dipole uses true value from the same gb (DipolePoleFromGb already
  // verified bitwise), identical on both sides.
  const tiegcm::DipolePole pole = tiegcm::DipolePoleFromGb(gb[1], gb[2], gb[3]);
  const tiegcm::ApexDipoleGeometry dipole = tiegcm::MakeDipoleGeometry(pole);
  auto ours = tiegcm::FindApex(state.yapx, 400.0, sz, gb, dipole);
  ASSERT_TRUE(ours.has_value()) << ours.error();
  double f_a = 0, f_alat = 0, f_alon = 0;
  t_unit_fndapx(&state.yapx[0][0], 400.0, sz, pole.colat, pole.elon, &f_a,
                &f_alat, &f_alon);
  EXPECT_DOUBLE_EQ(ours->a, f_a);
  EXPECT_DOUBLE_EQ(ours->alat, f_alat);
  EXPECT_DOUBLE_EQ(ours->alon, f_alon);
}

extern "C" {
void tiegcm_apex_mka(double date, double* gplat, double* gplon, double* gpalt,
                     int nlat, int nlon, int nalt, int* ier);
void t_unit_read_tables(double* x, double* y, double* z, double* v, int nlat,
                        int nlon, int nalt);
void t_unit_intrp(double glat, double glon, double alt, int nlat, int nlon,
                  int nalt, double* fx, double* fy, double* fz, double* fv,
                  double* dfxdth, double* dfydth, double* dfzdth,
                  double* dfvdth, double* dfxdln, double* dfydln,
                  double* dfzdln, double* dfvdln, double* dfxdh, double* dfydh,
                  double* dfzdh, double* dfvdh, int* ier);
void t_unit_adpl(double glat, double glon, double colat, double elon,
                 double* cth, double* sth, double* fx, double* fy, double* fz,
                 double* fv, double* dfxdth, double* dfydth, double* dfzdth,
                 double* dfvdth, double* dfxdln, double* dfydln, double* dfzdln,
                 double* dfvdln);
}

namespace {

// kNlat/kNlon/kNalt match the ApexFortranBackendTest fixture shape (73x146x2).
constexpr int kApexTestNlat = 73;
constexpr int kApexTestNlon = 146;
constexpr int kApexTestNalt = 2;

void FillApexTestGrid(std::vector<double>& gplat, std::vector<double>& gplon) {
  gplat.resize(static_cast<std::size_t>(kApexTestNlat));
  const double dellat = 180.0 / (kApexTestNlat - 1);
  for (int j = 0; j < kApexTestNlat; ++j) {
    gplat[static_cast<std::size_t>(j)] = j * dellat - 90.0;
  }
  gplon.resize(static_cast<std::size_t>(kApexTestNlon));
  const double dellon = 360.0 / (kApexTestNlon - 2);
  for (int i = 0; i < kApexTestNlon; ++i) {
    gplon[static_cast<std::size_t>(i)] = (i - 0.5) * dellon - 180.0;
  }
}

}  // namespace

// Apex-C: full-table comparison. Fortran builds tables via bind (same gb/gv
// injected) and C++ uses BuildApexTables; compare element by element. Grid
// matches ApexFortranBackendTest fixture shape (73x146x2, including ±90 pole
// rows to cover the kpol copy branch): Fortran module tables are allocated once
// and changing shape in the same process would corrupt/abort on shape mismatch.
TEST(ApexMath, BuildTablesMatchesFortranMka) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();
  const double date = 2002.0 + 80.0 / 365.25;
  auto coefs = tiegcm::ApexCoefficients(*table, date);
  ASSERT_TRUE(coefs.has_value()) << coefs.error();
  tiegcm_apex_set_cofrm(coefs->gb.data(), coefs->gv.data(),
                        tiegcm::kApexCoefSize);
  std::vector<double> gplat, gplon;
  FillApexTestGrid(gplat, gplon);
  const std::vector<double> gpalt = {90.0, 170.0};
  constexpr int kNlat = kApexTestNlat, kNlon = kApexTestNlon,
                kNalt = kApexTestNalt;
  int ier = 0;
  tiegcm_apex_mka(date, gplat.data(), gplon.data(),
                  const_cast<double*>(gpalt.data()), kNlat, kNlon, kNalt, &ier);
  ASSERT_EQ(ier, 0);
  const std::size_t n = static_cast<std::size_t>(kNlat) * kNlon * kNalt;
  std::vector<double> fx(n, 0.0), fy(n, 0.0), fz(n, 0.0), fv(n, 0.0);
  t_unit_read_tables(fx.data(), fy.data(), fz.data(), fv.data(), kNlat, kNlon,
                     kNalt);
  const tiegcm::DipolePole pole =
      tiegcm::DipolePoleFromGb(coefs->gb[1], coefs->gb[2], coefs->gb[3]);
  const tiegcm::ApexDipoleGeometry dipole = tiegcm::MakeDipoleGeometry(pole);
  auto ours = tiegcm::BuildApexTables(coefs->gb, coefs->gv, dipole, pole.vp,
                                      gplat, gplon, gpalt);
  ASSERT_TRUE(ours.has_value()) << ours.error();
  ASSERT_EQ(ours->x.size(), n);
  auto ulpdist = [&](double a, double b) -> std::uint64_t {
    if (a == b) return 0;
    if (!std::isfinite(a) || !std::isfinite(b)) return UINT64_MAX;
    std::int64_t ia = std::bit_cast<std::int64_t>(a);
    std::int64_t ib = std::bit_cast<std::int64_t>(b);
    // Ordered mapping (negatives reversed) for cross-sign ULP comparison.
    ia = ia < 0 ? INT64_MIN - ia : ia;
    ib = ib < 0 ? INT64_MIN - ib : ib;
    return static_cast<std::uint64_t>(ia > ib ? ia - ib : ib - ia);
  };
  const std::vector<double>* cols[4] = {&ours->x, &ours->y, &ours->z, &ours->v};
  const std::vector<double>* fcols[4] = {&fx, &fy, &fz, &fv};
  // Long chains (up to 200 tracing steps/point × IGRF+itrace per step) amplify
  // 1-ULP toolchain codegen differences: observed max across the full table is
  // 6 ULP. Using 16 ULP as the gate per repo convention (reordering/FMA fusion
  // breaks bitwise identity; placement gate was previously raised 8 -> 16 ULP).
  for (int c = 0; c < 4; ++c) {
    for (std::size_t k = 0; k < n; ++k) {
      EXPECT_LE(ulpdist((*cols[c])[k], (*fcols[c])[k]), 16u)
          << "col=" << c << " k=" << k << " cpp=" << (*cols[c])[k]
          << " for=" << (*fcols[c])[k];
      if (HasFailure()) break;
    }
    if (HasFailure()) break;
  }
  EXPECT_DOUBLE_EQ(ours->glatmx, 89.9);
  EXPECT_DOUBLE_EQ(ours->glatmn, -89.9);
}

// Apex-C: pointwise intrp differential test. Both sides use the same
// Fortran-built tables (read back and fed to C++) to isolate intrp/trilin
// (including both polar-correction branches). adpl is outside intrp and tested
// separately. Grid matches fixture shape (73x146x2) for the same reason above.
TEST(ApexMath, InterpMatchesFortranOnFortranTables) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();
  const double date = 2002.0 + 80.0 / 365.25;
  auto coefs = tiegcm::ApexCoefficients(*table, date);
  ASSERT_TRUE(coefs.has_value()) << coefs.error();
  tiegcm_apex_set_cofrm(coefs->gb.data(), coefs->gv.data(),
                        tiegcm::kApexCoefSize);
  std::vector<double> gplat, gplon;
  FillApexTestGrid(gplat, gplon);
  const std::vector<double> gpalt = {90.0, 170.0};
  constexpr int kNlat = kApexTestNlat, kNlon = kApexTestNlon,
                kNalt = kApexTestNalt;
  int ier = 0;
  tiegcm_apex_mka(date, gplat.data(), gplon.data(),
                  const_cast<double*>(gpalt.data()), kNlat, kNlon, kNalt, &ier);
  ASSERT_EQ(ier, 0);
  const std::size_t n = static_cast<std::size_t>(kNlat) * kNlon * kNalt;
  std::vector<double> fx(n, 0.0), fy(n, 0.0), fz(n, 0.0), fv(n, 0.0);
  t_unit_read_tables(fx.data(), fy.data(), fz.data(), fv.data(), kNlat, kNlon,
                     kNalt);
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  // All points lie in [-181.25, 181.25] longitude (intrp brackets raw glon, matching original).
  // 89.5/-89.5 trigger the N/S polar correction branches (threshold 90-2.5=87.5).
  const double pts[][3] = {{10.0, 100.0, 130.0},
                           {-30.5, 20.0, 95.0},
                           {89.5, 10.0, 100.0},
                           {-89.5, -100.0, 160.0},
                           {0.0, -181.25, 90.0}};
  for (const auto& p : pts) {
    double f[16] = {0};
    int ferr = 0;
    t_unit_intrp(p[0], p[1], p[2], kNlat, kNlon, kNalt, &f[0], &f[1], &f[2],
                 &f[3], &f[4], &f[5], &f[6], &f[7], &f[8], &f[9], &f[10],
                 &f[11], &f[12], &f[13], &f[14], &f[15], &ferr);
    auto ours = tiegcm::InterpField(fx, fy, fz, fv, kNlat, kNlon, kNalt, gplat,
                                    gplon, gpalt, p[0], p[1], p[2]);
    ASSERT_TRUE(ours.has_value())
        << p[0] << " " << p[1] << " " << p[2] << ours.error();
    EXPECT_EQ(ferr, 0);
    const double* names[16] = {
        &ours->fx,     &ours->fy,     &ours->fz,     &ours->fv,
        &ours->dfxdth, &ours->dfydth, &ours->dfzdth, &ours->dfvdth,
        &ours->dfxdln, &ours->dfydln, &ours->dfzdln, &ours->dfvdln,
        &ours->dfxdh,  &ours->dfydh,  &ours->dfzdh,  &ours->dfvdh};
    for (int k = 0; k < 16; ++k) {
      EXPECT_EQ(bits(*names[k]), bits(f[k]))
          << "pt=(" << p[0] << "," << p[1] << "," << p[2] << ") k=" << k;
      if (HasFailure()) break;
    }
    if (HasFailure()) break;
  }
  // Outside grid: both sides reject.
  {
    double f[16] = {0};
    int ferr = 0;
    t_unit_intrp(95.0, 100.0, 130.0, kNlat, kNlon, kNalt, &f[0], &f[1], &f[2],
                 &f[3], &f[4], &f[5], &f[6], &f[7], &f[8], &f[9], &f[10],
                 &f[11], &f[12], &f[13], &f[14], &f[15], &ferr);
    EXPECT_NE(ferr, 0);
    EXPECT_FALSE(tiegcm::InterpField(fx, fy, fz, fv, kNlat, kNlon, kNalt, gplat,
                                     gplon, gpalt, 95.0, 100.0, 130.0)
                     .has_value());
  }
}

// Apex-C: bitwise differential test for adpl. Dipole geometry uses the same
// pole as C++; initial values take nonzero partial derivatives; all 12 inouts
// are compared (note the cth/sth naming trap: cth=sin, sth=cos).
TEST(ApexMath, AddDipoleMatchesFortranBind) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();
  auto coefs = tiegcm::ApexCoefficients(*table, 2002.0 + 80.0 / 365.25);
  ASSERT_TRUE(coefs.has_value()) << coefs.error();
  const tiegcm::DipolePole pole =
      tiegcm::DipolePoleFromGb(coefs->gb[1], coefs->gb[2], coefs->gb[3]);
  const tiegcm::ApexDipoleGeometry dipole = tiegcm::MakeDipoleGeometry(pole);
  const double pts[][2] = {{10.0, 100.0},
                           {-30.5, 20.0},
                           {89.5, 10.0},
                           {-89.5, -100.0},
                           {0.0, -181.25}};
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  for (const auto& p : pts) {
    tiegcm::ApexField in{1.1,  -2.2,  3.3,  -4.4,  0.11, -0.22,
                         0.33, -0.44, 0.55, -0.66, 0.77, -0.88};
    double f_fx = in.fx, f_fy = in.fy, f_fz = in.fz, f_fv = in.fv;
    double f_tth[4] = {in.dfxdth, in.dfydth, in.dfzdth, in.dfvdth};
    double f_tln[4] = {in.dfxdln, in.dfydln, in.dfzdln, in.dfvdln};
    double f_cth = 0, f_sth = 0;
    t_unit_adpl(p[0], p[1], pole.colat, pole.elon, &f_cth, &f_sth, &f_fx, &f_fy,
                &f_fz, &f_fv, &f_tth[0], &f_tth[1], &f_tth[2], &f_tth[3],
                &f_tln[0], &f_tln[1], &f_tln[2], &f_tln[3]);
    const tiegcm::ApexField ours = tiegcm::AddDipole(in, p[0], p[1], dipole);
    EXPECT_EQ(bits(ours.fx), bits(f_fx)) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.fy), bits(f_fy)) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.fz), bits(f_fz)) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.fv), bits(f_fv)) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.dfxdth), bits(f_tth[0])) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.dfydth), bits(f_tth[1])) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.dfzdth), bits(f_tth[2])) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.dfvdth), bits(f_tth[3])) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.dfxdln), bits(f_tln[0])) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.dfydln), bits(f_tln[1])) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.dfzdln), bits(f_tln[2])) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.dfvdln), bits(f_tln[3])) << p[0] << "," << p[1];
    if (HasFailure()) break;
  }
}

extern "C" {
void t_unit_set_vp(double vp);
void t_unit_glatlim(double* gmx, double* gmn);
void t_unit_gradxyzv(double alt, double cth, double sth, double dfxdth,
                     double dfydth, double dfzdth, double dfvdth, double dfxdln,
                     double dfydln, double dfzdln, double dfvdln, double dfxdh,
                     double dfydh, double dfzdh, double dfvdh, double* gradx,
                     double* grady, double* gradz, double* gradv);
void t_unit_grapxyzv(double alt, double cth, double sth, double dfxdln,
                     double dfydln, double dfzdln, double dfvdln, double* ex,
                     double* ey, double* ez, double* ev);
void t_unit_gradlpv(double hr, double alt, double fx, double fy, double fz,
                    double fv, const double* gradx, const double* grady,
                    const double* gradz, const double* gradv, double* xlatm,
                    double* xlonm, double* vmp, double* grclm, double* clmgrp,
                    double* qdlat, double* rgrlp, double* b, double* clm,
                    double* r3_2);
void t_unit_basevec(double hr, double xlatm, const double* grclm,
                    const double* clmgrp, const double* rgrlp, const double* b,
                    double clm, double r3_2, double* bmag, double* sim,
                    double* si, double* f, double* d, double* w, double* bhat,
                    double* d1, double* d2, double* d3, double* e1, double* e2,
                    double* e3, double* f1, double* f2);
void tiegcm_apex_mall(double glat, double glon, double alt, double hr,
                      double* bmag, double* b, double* si, double* sim,
                      double* alon, double* xlatm, double* xlatqd, double* dd,
                      double* be3, double* ff, double* d1, double* d2,
                      double* e1, double* e2, double* f1, double* f2, int* ier);
}

// Apex-D: bitwise differential test for gradxyzv. cth/sth follow the adpl naming trap (sin/cos).
TEST(ApexMath, GradXyzVMatchesFortran) {
  const double dtr = tiegcm::ApexDegreesToRadians();
  const double cth = std::sin(10.0 * dtr);
  const double sth = std::cos(10.0 * dtr);
  tiegcm::ApexField field{0.08,  0.02,   0.5,   1.0,    0.001, -0.002,
                          0.003, -0.004, 0.005, -0.006, 0.007, -0.008};
  double gx[3] = {0}, gy[3] = {0}, gz[3] = {0}, gv[3] = {0};
  t_unit_gradxyzv(130.0, cth, sth, field.dfxdth, field.dfydth, field.dfzdth,
                  field.dfvdth, field.dfxdln, field.dfydln, field.dfzdln,
                  field.dfvdln, 0.0009, -0.0008, 0.0007, -0.0006, gx, gy, gz,
                  gv);
  const tiegcm::FieldGrads ours = tiegcm::GradXyzV(
      130.0, cth, sth, field, 0.0009, -0.0008, 0.0007, -0.0006);
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(bits(ours.x[i]), bits(gx[i])) << i;
    EXPECT_EQ(bits(ours.y[i]), bits(gy[i])) << i;
    EXPECT_EQ(bits(ours.z[i]), bits(gz[i])) << i;
    EXPECT_EQ(bits(ours.v[i]), bits(gv[i])) << i;
  }
}

// Apex-D: bitwise differential test for grapxyzv (compares only the 4 eastward quantities).
TEST(ApexMath, GradEastNearPoleMatchesFortran) {
  const double dtr = tiegcm::ApexDegreesToRadians();
  const double cth = std::sin(89.9 * dtr);
  const double sth = std::cos(89.9 * dtr);
  double ex = 0, ey = 0, ez = 0, ev = 0;
  t_unit_grapxyzv(130.0, cth, sth, 0.005, -0.006, 0.007, -0.008, &ex, &ey, &ez,
                  &ev);
  const std::array<double, 4> ours =
      tiegcm::GradEastNearPole(130.0, cth, sth, 0.005, -0.006, 0.007, -0.008);
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  EXPECT_EQ(bits(ours[0]), bits(ex));
  EXPECT_EQ(bits(ours[1]), bits(ey));
  EXPECT_EQ(bits(ours[2]), bits(ez));
  EXPECT_EQ(bits(ours[3]), bits(ev));
}

// Apex-D: bitwise differential test for gradlpv. hr==alt (sqrror=1, clm=clp<=1, does not trigger STOP).
TEST(ApexMath, GradLpvMatchesFortran) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();
  auto coefs = tiegcm::ApexCoefficients(*table, 2002.0 + 80.0 / 365.25);
  ASSERT_TRUE(coefs.has_value()) << coefs.error();
  const tiegcm::DipolePole pole =
      tiegcm::DipolePoleFromGb(coefs->gb[1], coefs->gb[2], coefs->gb[3]);
  t_unit_set_vp(pole.vp);
  const double gx[3] = {1e-4, -2e-4, 3e-5};
  const double gy[3] = {-4e-5, 5e-4, -6e-5};
  const double gz[3] = {7e-5, -8e-5, 9e-6};
  const double gv[3] = {-1e-4, 2e-4, 3e-6};
  double f_xlatm = 0, f_alon = 0, f_vmp = 0, f_qdlat = 0, f_clm = 0, f_r3_2 = 0;
  double f_grclm[3] = {0}, f_clmgrp[3] = {0}, f_rgrlp[3] = {0}, f_b[3] = {0};
  t_unit_gradlpv(130.0, 130.0, 0.08, 0.02, 0.5, 1.0, gx, gy, gz, gv, &f_xlatm,
                 &f_alon, &f_vmp, f_grclm, f_clmgrp, &f_qdlat, f_rgrlp, f_b,
                 &f_clm, &f_r3_2);
  tiegcm::FieldGrads grads;
  grads.x = {gx[0], gx[1], gx[2]};
  grads.y = {gy[0], gy[1], gy[2]};
  grads.z = {gz[0], gz[1], gz[2]};
  grads.v = {gv[0], gv[1], gv[2]};
  auto ours =
      tiegcm::GradLpv(130.0, 130.0, 0.08, 0.02, 0.5, 1.0, grads, pole.vp);
  ASSERT_TRUE(ours.has_value()) << ours.error();
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  EXPECT_EQ(bits(ours->xlatm_deg), bits(f_xlatm));
  EXPECT_EQ(bits(ours->alon_deg), bits(f_alon));
  EXPECT_EQ(bits(ours->vmp), bits(f_vmp));
  EXPECT_EQ(bits(ours->qdlat_deg), bits(f_qdlat));
  EXPECT_EQ(bits(ours->clm), bits(f_clm));
  EXPECT_EQ(bits(ours->r3_2), bits(f_r3_2));
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(bits(ours->grclm[i]), bits(f_grclm[i])) << i;
    EXPECT_EQ(bits(ours->clmgrp[i]), bits(f_clmgrp[i])) << i;
    EXPECT_EQ(bits(ours->rgrlp[i]), bits(f_rgrlp[i])) << i;
    EXPECT_EQ(bits(ours->b[i]), bits(f_b[i])) << i;
  }
}

// Apex-D: bitwise differential test for basevec (all 17 quantities, including bhat/d3/e3 intermediates).
TEST(ApexMath, BaseVecMatchesFortran) {
  const double grclm[3] = {1e-4, -2e-4, 3e-5};
  const double clmgrp[3] = {-4e-5, 5e-4, -6e-5};
  const double rgrlp[3] = {700.0, -300.0, 50.0};
  const double b[3] = {20000.0, -5000.0, 40000.0};
  double f_bmag = 0, f_sim = 0, f_si = 0, f_f = 0, f_d = 0, f_w = 0;
  double f_bhat[3] = {0}, f_d1[3] = {0}, f_d2[3] = {0}, f_d3[3] = {0};
  double f_e1[3] = {0}, f_e2[3] = {0}, f_e3[3] = {0}, f_f1[2] = {0},
         f_f2[2] = {0};
  t_unit_basevec(130.0, 25.0, grclm, clmgrp, rgrlp, b, 0.9, 1.0, &f_bmag,
                 &f_sim, &f_si, &f_f, &f_d, &f_w, f_bhat, f_d1, f_d2, f_d3,
                 f_e1, f_e2, f_e3, f_f1, f_f2);
  const tiegcm::BaseVecResult ours = tiegcm::BaseVec(
      130.0, 25.0, {grclm[0], grclm[1], grclm[2]},
      {clmgrp[0], clmgrp[1], clmgrp[2]}, {rgrlp[0], rgrlp[1], rgrlp[2]},
      {b[0], b[1], b[2]}, 0.9, 1.0);
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  EXPECT_EQ(bits(ours.bmag), bits(f_bmag));
  EXPECT_EQ(bits(ours.sim), bits(f_sim));
  EXPECT_EQ(bits(ours.si), bits(f_si));
  EXPECT_EQ(bits(ours.f), bits(f_f));
  EXPECT_EQ(bits(ours.d), bits(f_d));
  EXPECT_EQ(bits(ours.w), bits(f_w));
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(bits(ours.bhat[i]), bits(f_bhat[i])) << i;
    EXPECT_EQ(bits(ours.d1[i]), bits(f_d1[i])) << i;
    EXPECT_EQ(bits(ours.d2[i]), bits(f_d2[i])) << i;
    EXPECT_EQ(bits(ours.d3[i]), bits(f_d3[i])) << i;
    EXPECT_EQ(bits(ours.e1[i]), bits(f_e1[i])) << i;
    EXPECT_EQ(bits(ours.e2[i]), bits(f_e2[i])) << i;
    EXPECT_EQ(bits(ours.e3[i]), bits(f_e3[i])) << i;
  }
  EXPECT_EQ(bits(ours.f1[0]), bits(f_f1[0]));
  EXPECT_EQ(bits(ours.f1[1]), bits(f_f1[1]));
  EXPECT_EQ(bits(ours.f2[0]), bits(f_f2[0]));
  EXPECT_EQ(bits(ours.f2[1]), bits(f_f2[1]));
}

// Apex-D: full-chain comparison. Fortran builds tables + runs mall via bind;
// both sides share identical tables (read Fortran tables into C++, isolating
// the 16 ULP from mka); test points cover normal, N/S polar branches, and
// out-of-grid. be3 is computed from bmag/d on both sides (not returned by bind)
// and compared using the same formula.
TEST(ApexMath, MallMatchesFortranMall) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();
  const double date = 2002.0 + 80.0 / 365.25;
  auto coefs = tiegcm::ApexCoefficients(*table, date);
  ASSERT_TRUE(coefs.has_value()) << coefs.error();
  tiegcm_apex_set_cofrm(coefs->gb.data(), coefs->gv.data(),
                        tiegcm::kApexCoefSize);
  std::vector<double> gplat, gplon;
  FillApexTestGrid(gplat, gplon);
  const std::vector<double> gpalt = {90.0, 170.0};
  constexpr int kNlat = kApexTestNlat, kNlon = kApexTestNlon,
                kNalt = kApexTestNalt;
  int ier = 0;
  tiegcm_apex_mka(date, gplat.data(), gplon.data(),
                  const_cast<double*>(gpalt.data()), kNlat, kNlon, kNalt, &ier);
  ASSERT_EQ(ier, 0);
  // C++ tables: take values freshly built by Fortran (t_unit_read_tables) and
  // read back grid + glatmx/mn via bind so inputs before mall are bitwise identical.
  const std::size_t n = static_cast<std::size_t>(kNlat) * kNlon * kNalt;
  tiegcm::ApexTables tables;
  tables.nlat = kNlat;
  tables.nlon = kNlon;
  tables.nalt = kNalt;
  tables.glat = gplat;
  tables.glon = gplon;
  tables.galt = gpalt;
  tables.x.assign(n, 0.0);
  tables.y.assign(n, 0.0);
  tables.z.assign(n, 0.0);
  tables.v.assign(n, 0.0);
  t_unit_read_tables(tables.x.data(), tables.y.data(), tables.z.data(),
                     tables.v.data(), kNlat, kNlon, kNalt);
  t_unit_glatlim(&tables.glatmx, &tables.glatmn);
  const tiegcm::DipolePole pole =
      tiegcm::DipolePoleFromGb(coefs->gb[1], coefs->gb[2], coefs->gb[3]);
  const tiegcm::ApexDipoleGeometry dipole = tiegcm::MakeDipoleGeometry(pole);
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  const double pts[][4] = {
      {10.0, 100.0, 130.0, 130.0},    // Normal
      {-30.5, 20.0, 95.0, 95.0},      // Normal (low altitude)
      {90.0, 10.0, 130.0, 130.0},     // North pole branch
      {-90.0, -100.0, 160.0, 160.0},  // South pole branch
      {0.0, -181.25, 90.0, 90.0},     // Longitude edge
      {45.0, 60.0, 130.0, 90.0},      // hr < alt
  };
  for (const auto& p : pts) {
    double f_bmag = 0, f_si = 0, f_sim = 0, f_alon = 0, f_xlatm = 0,
           f_xlatqd = 0, f_dd = 0, f_be3 = 0, f_ff = 0;
    double f_b[3] = {0}, f_d1[3] = {0}, f_d2[3] = {0}, f_e1[3] = {0},
           f_e2[3] = {0}, f_f1[2] = {0}, f_f2[2] = {0};
    int f_ier = -1;
    tiegcm_apex_mall(p[0], p[1], p[2], p[3], &f_bmag, f_b, &f_si, &f_sim,
                     &f_alon, &f_xlatm, &f_xlatqd, &f_dd, &f_be3, &f_ff, f_d1,
                     f_d2, f_e1, f_e2, f_f1, f_f2, &f_ier);
    auto ours =
        tiegcm::ApexMall(tables, dipole, pole.vp, p[0], p[1], p[2], p[3]);
    ASSERT_TRUE(ours.has_value())
        << p[0] << " " << p[1] << " " << p[2] << " " << p[3] << ours.error();
    EXPECT_EQ(ours->ier, f_ier) << p[0] << "," << p[1];
    ASSERT_EQ(f_ier, 0);
    EXPECT_EQ(bits(ours->point.bmag), bits(f_bmag));
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(bits(ours->point.b[i]), bits(f_b[i])) << i;
      EXPECT_EQ(bits(ours->point.d1[i]), bits(f_d1[i])) << i;
      EXPECT_EQ(bits(ours->point.d2[i]), bits(f_d2[i])) << i;
      EXPECT_EQ(bits(ours->point.e1[i]), bits(f_e1[i])) << i;
      EXPECT_EQ(bits(ours->point.e2[i]), bits(f_e2[i])) << i;
    }
    EXPECT_EQ(bits(ours->point.si), bits(f_si));
    EXPECT_EQ(bits(ours->point.sim), bits(f_sim));
    EXPECT_EQ(bits(ours->point.alon), bits(f_alon));
    EXPECT_EQ(bits(ours->point.xlatm), bits(f_xlatm));
    EXPECT_EQ(bits(ours->point.xlatqd), bits(f_xlatqd));
    EXPECT_EQ(bits(ours->point.d), bits(f_dd));
    EXPECT_EQ(bits(ours->point.be3), bits(f_be3));
    EXPECT_EQ(bits(ours->point.f), bits(f_ff));
    EXPECT_EQ(bits(ours->point.f1[0]), bits(f_f1[0]));
    EXPECT_EQ(bits(ours->point.f1[1]), bits(f_f1[1]));
    EXPECT_EQ(bits(ours->point.f2[0]), bits(f_f2[0]));
    EXPECT_EQ(bits(ours->point.f2[1]), bits(f_f2[1]));
    if (HasFailure()) break;
  }
  // Outside grid: both sides set ier=1 and fill outputs with xmiss.
  {
    double f_bmag = 0, f_si = 0, f_sim = 0, f_alon = 0, f_xlatm = 0,
           f_xlatqd = 0, f_dd = 0, f_be3 = 0, f_ff = 0;
    double f_b[3] = {0}, f_d1[3] = {0}, f_d2[3] = {0}, f_e1[3] = {0},
           f_e2[3] = {0}, f_f1[2] = {0}, f_f2[2] = {0};
    int f_ier = -1;
    tiegcm_apex_mall(10.0, 100.0, 500.0, 130.0, &f_bmag, f_b, &f_si, &f_sim,
                     &f_alon, &f_xlatm, &f_xlatqd, &f_dd, &f_be3, &f_ff, f_d1,
                     f_d2, f_e1, f_e2, f_f1, f_f2, &f_ier);
    EXPECT_EQ(f_ier, 1);
    EXPECT_DOUBLE_EQ(f_bmag, tiegcm::kApexMissing);
    auto ours =
        tiegcm::ApexMall(tables, dipole, pole.vp, 10.0, 100.0, 500.0, 130.0);
    ASSERT_TRUE(ours.has_value());
    EXPECT_EQ(ours->ier, 1);
    EXPECT_DOUBLE_EQ(ours->point.bmag, tiegcm::kApexMissing);
    EXPECT_DOUBLE_EQ(ours->point.d, tiegcm::kApexMissing);
  }
}

extern "C" {
void t_unit_gm2gc(double gmlat, double gmlon, double colat, double elon,
                  double* gclat, double* gclon);
void tiegcm_apex_q2g(double qdlat, double qdlon, double alt, double* gdlat,
                     double* gdlon, int* ier);
}

// Apex-E: bitwise differential test for gm2gc (including ctc clamping and one-sided wrap).
TEST(ApexMath, DipoleToGeoGuessMatchesFortran) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();
  auto coefs = tiegcm::ApexCoefficients(*table, 2002.0 + 80.0 / 365.25);
  ASSERT_TRUE(coefs.has_value()) << coefs.error();
  const tiegcm::DipolePole pole =
      tiegcm::DipolePoleFromGb(coefs->gb[1], coefs->gb[2], coefs->gb[3]);
  const tiegcm::ApexDipoleGeometry dipole = tiegcm::MakeDipoleGeometry(pole);
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  const double pts[][2] = {{10.0, 100.0}, {-30.0, 20.0},   {60.0, -45.0},
                           {85.0, 10.0},  {-85.0, -100.0}, {0.0, -181.25},
                           {0.0, 179.0},  {-45.0, 300.0}};
  for (const auto& p : pts) {
    double f_lat = 0, f_lon = 0;
    t_unit_gm2gc(p[0], p[1], pole.colat, pole.elon, &f_lat, &f_lon);
    const tiegcm::GeocentricGuess ours =
        tiegcm::DipoleToGeoGuess(p[0], p[1], dipole);
    EXPECT_EQ(bits(ours.glat_deg), bits(f_lat)) << p[0] << "," << p[1];
    EXPECT_EQ(bits(ours.glon_deg), bits(f_lon)) << p[0] << "," << p[1];
    if (HasFailure()) break;
  }
}

// Apex-E: full-chain q2g comparison. Shared table source (built by Fortran and
// read back); points cover normal, near-pole, and ±90 offset branches. Converged
// points compare gdlat/gdlon/ier bitwise.
TEST(ApexMath, QuasiDipoleToGeoMatchesFortran) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();
  const double date = 2002.0 + 80.0 / 365.25;
  auto coefs = tiegcm::ApexCoefficients(*table, date);
  ASSERT_TRUE(coefs.has_value()) << coefs.error();
  tiegcm_apex_set_cofrm(coefs->gb.data(), coefs->gv.data(),
                        tiegcm::kApexCoefSize);
  std::vector<double> gplat, gplon;
  FillApexTestGrid(gplat, gplon);
  const std::vector<double> gpalt = {90.0, 170.0};
  constexpr int kNlat = kApexTestNlat, kNlon = kApexTestNlon,
                kNalt = kApexTestNalt;
  int ier = 0;
  tiegcm_apex_mka(date, gplat.data(), gplon.data(),
                  const_cast<double*>(gpalt.data()), kNlat, kNlon, kNalt, &ier);
  ASSERT_EQ(ier, 0);
  const std::size_t n = static_cast<std::size_t>(kNlat) * kNlon * kNalt;
  tiegcm::ApexTables tables;
  tables.nlat = kNlat;
  tables.nlon = kNlon;
  tables.nalt = kNalt;
  tables.glat = gplat;
  tables.glon = gplon;
  tables.galt = gpalt;
  tables.x.assign(n, 0.0);
  tables.y.assign(n, 0.0);
  tables.z.assign(n, 0.0);
  tables.v.assign(n, 0.0);
  t_unit_read_tables(tables.x.data(), tables.y.data(), tables.z.data(),
                     tables.v.data(), kNlat, kNlon, kNalt);
  t_unit_glatlim(&tables.glatmx, &tables.glatmn);
  const tiegcm::DipolePole pole =
      tiegcm::DipolePoleFromGb(coefs->gb[1], coefs->gb[2], coefs->gb[3]);
  const tiegcm::ApexDipoleGeometry dipole = tiegcm::MakeDipoleGeometry(pole);
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  const double pts[][3] = {
      {10.0, 100.0, 130.0},    // Normal
      {-30.0, 20.0, 95.0},     // Low altitude
      {60.0, -45.0, 130.0},    // Mid-latitude
      {85.0, 10.0, 130.0},     // Near north pole (iterates into polar branch)
      {-85.0, -100.0, 160.0},  // Near south pole
      {90.0, 0.0, 130.0},      // +90 offset branch
      {-90.0, 50.0, 130.0},    // -90 offset branch
      {0.0, -181.25, 90.0},    // Longitude edge
  };
  for (const auto& p : pts) {
    double f_lat = 0, f_lon = 0;
    int f_ier = -1;
    tiegcm_apex_q2g(p[0], p[1], p[2], &f_lat, &f_lon, &f_ier);
    auto ours = tiegcm::QuasiDipoleToGeo(tables, dipole, p[0], p[1], p[2]);
    ASSERT_TRUE(ours.has_value())
        << p[0] << " " << p[1] << " " << p[2] << ours.error();
    EXPECT_EQ(ours->ier, f_ier) << p[0] << "," << p[1];
    if (f_ier == 0) {
      EXPECT_EQ(bits(ours->gdlat_deg), bits(f_lat)) << p[0] << "," << p[1];
      EXPECT_EQ(bits(ours->gdlon_deg), bits(f_lon)) << p[0] << "," << p[1];
    }
    if (HasFailure()) break;
  }
}

// Apex-E: mall->q2g round-trip. geo -> Mall -> (xlatqd,alon) -> Q2g -> geo.
// Convergence criterion chord² <= 7.6e-11 guarantees angular error ~5e-4 deg;
// gate is 1e-3 (2x margin; legacy reverse-direction tolerance is 0.2 deg).
TEST(ApexMath, MallQ2gRoundTripMatchesFortran) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();
  const double date = 2002.0 + 80.0 / 365.25;
  auto coefs = tiegcm::ApexCoefficients(*table, date);
  ASSERT_TRUE(coefs.has_value()) << coefs.error();
  tiegcm_apex_set_cofrm(coefs->gb.data(), coefs->gv.data(),
                        tiegcm::kApexCoefSize);
  std::vector<double> gplat, gplon;
  FillApexTestGrid(gplat, gplon);
  const std::vector<double> gpalt = {90.0, 170.0};
  constexpr int kNlat = kApexTestNlat, kNlon = kApexTestNlon,
                kNalt = kApexTestNalt;
  int ier = 0;
  tiegcm_apex_mka(date, gplat.data(), gplon.data(),
                  const_cast<double*>(gpalt.data()), kNlat, kNlon, kNalt, &ier);
  ASSERT_EQ(ier, 0);
  const std::size_t n = static_cast<std::size_t>(kNlat) * kNlon * kNalt;
  tiegcm::ApexTables tables;
  tables.nlat = kNlat;
  tables.nlon = kNlon;
  tables.nalt = kNalt;
  tables.glat = gplat;
  tables.glon = gplon;
  tables.galt = gpalt;
  tables.x.assign(n, 0.0);
  tables.y.assign(n, 0.0);
  tables.z.assign(n, 0.0);
  tables.v.assign(n, 0.0);
  t_unit_read_tables(tables.x.data(), tables.y.data(), tables.z.data(),
                     tables.v.data(), kNlat, kNlon, kNalt);
  t_unit_glatlim(&tables.glatmx, &tables.glatmn);
  const tiegcm::DipolePole pole =
      tiegcm::DipolePoleFromGb(coefs->gb[1], coefs->gb[2], coefs->gb[3]);
  const tiegcm::ApexDipoleGeometry dipole = tiegcm::MakeDipoleGeometry(pole);
  const double pts[][2] = {{10.0, 100.0}, {-30.0, 20.0}, {45.0, -60.0}};
  for (const auto& p : pts) {
    auto m =
        tiegcm::ApexMall(tables, dipole, pole.vp, p[0], p[1], 130.0, 130.0);
    ASSERT_TRUE(m.has_value());
    ASSERT_EQ(m->ier, 0);
    auto q = tiegcm::QuasiDipoleToGeo(tables, dipole, m->point.xlatqd,
                                      m->point.alon, 130.0);
    ASSERT_TRUE(q.has_value()) << q.error();
    ASSERT_EQ(q->ier, 0);
    EXPECT_NEAR(q->gdlat_deg, p[0], 1e-3) << p[0] << "," << p[1];
    // Longitude wrap: compare difference modulo 360.
    double dlon = std::abs(q->gdlon_deg - p[1]);
    dlon = std::min(dlon, 360.0 - dlon);
    EXPECT_LE(dlon, 1e-3) << p[0] << "," << p[1];
    if (HasFailure()) break;
  }
}

// Apex-E: C++ backend vs Fortran backend (same coefficient file, grid, and date).
// Gates: Mall quantities rel <= 1e-12 (observed 1.7e-15; formula/index mismatch
// would differ by orders of magnitude); Q2g difference <= 1e-3 deg (same origin
// as round-trip gate: each converges within ~5e-4 deg); Pole/Sunloc bitwise
// (both cache identical coefficients, kernels individually verified bitwise).
TEST(ApexMath, CppBackendMatchesFortranBackend) {
  auto table = tiegcm::IgrfTable::Load(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(table.has_value()) << table.error();
  // Sunloc computes the dipole on the fly from the UT formula (sunloc_apex
  // convention) rather than reusing the Setup cache in C++. To preserve the
  // "bitwise with same coefficients" test intent, pass Sunloc's live-computed
  // date (day/365 + secs/86400/365) to Setup instead of 365.25.
  const double date = 2002.0 + 80.0 / 365.0 + 43200.0 / 86400.0 / 365.0;
  std::vector<double> gplat, gplon;
  FillApexTestGrid(gplat, gplon);
  const std::vector<double> gpalt = {90.0, 170.0};
  tiegcm::ApexFortranBackend fbe;
  fbe.UseIgrfTable(*table);
  ASSERT_EQ(fbe.Setup(date, gplat, gplon, gpalt), 0) << fbe.note();
  tiegcm::ApexCppBackend cbe;
  cbe.UseIgrfTable(*table);
  ASSERT_EQ(cbe.Setup(date, gplat, gplon, gpalt), 0) << cbe.note();
  const double pts[][4] = {
      {10.0, 100.0, 130.0, 130.0},
      {90.0, 10.0, 130.0, 130.0},
      {-90.0, -100.0, 160.0, 160.0},
      {0.0, -181.25, 90.0, 90.0},
  };
  auto rel = [](double a, double b) {
    return std::abs(a - b) / std::max(1.0, std::abs(b));
  };
  for (const auto& p : pts) {
    int fi = -1, ci = -2;
    const tiegcm::ApexPoint f = fbe.Mall(p[0], p[1], p[2], p[3], &fi);
    const tiegcm::ApexPoint c = cbe.Mall(p[0], p[1], p[2], p[3], &ci);
    EXPECT_EQ(ci, fi);
    ASSERT_EQ(fi, 0);
    EXPECT_LE(rel(c.bmag, f.bmag), 1e-12);
    EXPECT_LE(rel(c.si, f.si), 1e-12);
    EXPECT_LE(rel(c.sim, f.sim), 1e-12);
    EXPECT_LE(rel(c.alon, f.alon), 1e-12);
    EXPECT_LE(rel(c.xlatm, f.xlatm), 1e-12);
    EXPECT_LE(rel(c.xlatqd, f.xlatqd), 1e-12);
    EXPECT_LE(rel(c.d, f.d), 1e-12);
    EXPECT_LE(rel(c.be3, f.be3), 1e-12);
    EXPECT_LE(rel(c.f, f.f), 1e-12);
    for (int i = 0; i < 3; ++i) {
      EXPECT_LE(rel(c.b[i], f.b[i]), 1e-12) << i;
      EXPECT_LE(rel(c.d1[i], f.d1[i]), 1e-12) << i;
      EXPECT_LE(rel(c.d2[i], f.d2[i]), 1e-12) << i;
      EXPECT_LE(rel(c.e1[i], f.e1[i]), 1e-12) << i;
      EXPECT_LE(rel(c.e2[i], f.e2[i]), 1e-12) << i;
    }
    EXPECT_LE(rel(c.f1[0], f.f1[0]), 1e-12);
    EXPECT_LE(rel(c.f1[1], f.f1[1]), 1e-12);
    EXPECT_LE(rel(c.f2[0], f.f2[0]), 1e-12);
    EXPECT_LE(rel(c.f2[1], f.f2[1]), 1e-12);
    if (HasFailure()) break;
  }
  for (const auto& p : pts) {
    const tiegcm::GeoPoint f = fbe.Q2g(p[0], p[1], p[2]);
    const tiegcm::GeoPoint c = cbe.Q2g(p[0], p[1], p[2]);
    EXPECT_EQ(c.ier, f.ier);
    if (f.ier == 0) {
      EXPECT_NEAR(c.gdlat_deg, f.gdlat_deg, 1e-3);
      double dl = std::abs(c.gdlon_deg - f.gdlon_deg);
      EXPECT_LE(std::min(dl, 360.0 - dl), 1e-3);
    }
    if (HasFailure()) break;
  }
  const tiegcm::DipolePole fp = fbe.Pole(date);
  const tiegcm::DipolePole cp = cbe.Pole(date);
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  EXPECT_EQ(bits(cp.colat), bits(fp.colat));
  EXPECT_EQ(bits(cp.elon), bits(fp.elon));
  EXPECT_EQ(bits(cp.vp), bits(fp.vp));
  const tiegcm::SunLocation fs = fbe.Sunloc(2002, 80, 43200.0);
  const tiegcm::SunLocation cs = cbe.Sunloc(2002, 80, 43200.0);
  EXPECT_EQ(bits(cs.subsol_lat_deg), bits(fs.subsol_lat_deg));
  EXPECT_EQ(bits(cs.subsol_lon_deg), bits(fs.subsol_lon_deg));
  EXPECT_EQ(bits(cs.dipole_lon_deg), bits(fs.dipole_lon_deg));
}

// Empty-table guard: Mall before Setup sees zero-sized tables; both
// InterpField and Mall must reject cleanly instead of out-of-bounds front()/indexing.
TEST(ApexMath, InterpAndMallRejectEmptyTables) {
  const std::vector<double> empty;
  EXPECT_FALSE(tiegcm::InterpField(empty, empty, empty, empty, 0, 0, 0, empty,
                                   empty, empty, 10.0, 100.0, 130.0)
                   .has_value());
  tiegcm::ApexTables tables;
  tiegcm::DipolePole pole{10.0, 288.0, 1.0e7};
  const tiegcm::ApexDipoleGeometry dipole = tiegcm::MakeDipoleGeometry(pole);
  auto m = tiegcm::ApexMall(tables, dipole, pole.vp, 10.0, 100.0, 130.0, 130.0);
  ASSERT_TRUE(m.has_value());
  EXPECT_EQ(m->ier, 1);
  EXPECT_DOUBLE_EQ(m->point.bmag, tiegcm::kApexMissing);
}

// Production solar longitude (sunloc_apex): C++ live-computed dipole from file
// table vs Fortran builtin table. Geometry Setup uses /366 (apxparm convention)
// while sunloc uses day/365; both tables match bitwise at the same date, so
// solar longitude must match bitwise. Locks the 2026-10-28 TIEPOT 7e-4 root
// cause (2.5e-05° dipole date delta amplified by MLT rotation).
TEST(ApexMath, CppSunlocMatchesFortranBuiltin) {
  tiegcm::ApexFortranBackend fbe;
  fbe.UseApexBuiltinTable();
  // Builtin-table selection only takes effect on the Fortran module globals
  // (external_coefs) inside Setup; omitting Setup reuses coefficients injected
  // by the previous test (order dependence). Call Setup once here.
  {
    std::vector<double> gplat, gplon;
    FillApexTestGrid(gplat, gplon);
    const std::vector<double> gpalt = {90.0, 170.0};
    ASSERT_EQ(fbe.Setup(2002.0 + 81.0 / 366.0, gplat, gplon, gpalt), 0)
        << fbe.note();
  }
  tiegcm::ApexCppBackend cbe;
  auto loaded = cbe.UseIgrfFile(tiegcm::testing::IgrfCoeffsPath());
  ASSERT_TRUE(loaded) << loaded.error();
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  // Midnight step near day boundary (synth2 one-step call site) + noon reference.
  for (const auto [day, secs] : std::vector<std::pair<int, double>>{
           {81, 30.0}, {80, 43200.0}, {81, 0.0}}) {
    const tiegcm::SunLocation fs = fbe.Sunloc(2002, day, secs);
    const tiegcm::SunLocation cs = cbe.Sunloc(2002, day, secs);
    EXPECT_EQ(bits(cs.subsol_lat_deg), bits(fs.subsol_lat_deg))
        << "day " << day << " secs " << secs;
    EXPECT_EQ(bits(cs.subsol_lon_deg), bits(fs.subsol_lon_deg))
        << "day " << day << " secs " << secs;
    EXPECT_EQ(bits(cs.dipole_lon_deg), bits(fs.dipole_lon_deg))
        << "day " << day << " secs " << secs;
  }
}
