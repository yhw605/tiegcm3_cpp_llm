// GSWM lower boundary (file reading, monthly/hourly interpolation, periodic points, background superposition) and helium coefficients.
#include <gtest/gtest.h>
#include <netcdf.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <vector>

#include "bgrddata.h"
#include "climatology.h"
#include "eclipse.h"
#include "gpi.h"
#include "gswm.h"
#include "helium.h"
#include "hough.h"
#include "imf.h"
#include "lower_boundary.h"
#include "nudge.h"
#include "see.h"
#include "test_data.h"

namespace {

constexpr int kNlon = 2;
constexpr int kNlat = 2;

std::size_t Idx4(int hour, int month0, int j, int i) {
  return ((static_cast<std::size_t>(hour) * 12 + month0) * kNlat + j) * kNlon +
         i;
}

double Tag(int hour, int month1, int j, int i) {
  return 10000.0 * month1 + 100.0 * hour + 10.0 * j + i;
}

tiegcm::GswmClimatology Synthetic() {
  tiegcm::GswmClimatology c;
  c.nlon = kNlon;
  c.nlat = kNlat;
  const std::size_t n = 24 * 12 * kNlat * kNlon;
  c.z.assign(n, 0.0);
  c.tn.assign(n, 0.0);
  c.un.assign(n, 0.0);
  c.vn.assign(n, 0.0);
  for (int month1 = 1; month1 <= 12; ++month1) {
    for (int hour = 0; hour < 24; ++hour) {
      for (int j = 0; j < kNlat; ++j) {
        for (int i = 0; i < kNlon; ++i) {
          const std::size_t id = Idx4(hour, month1 - 1, j, i);
          c.z[id] = Tag(hour, month1, j, i);
          c.tn[id] = Tag(hour, month1, j, i) + 0.25;
          c.un[id] = Tag(hour, month1, j, i) + 0.5;
          c.vn[id] = Tag(hour, month1, j, i) + 0.75;
        }
      }
    }
  }
  return c;
}

double Lerp(double a, double b, double frac) { return (b - a) * frac + a; }

std::filesystem::path DataRoot() {
  if (const char* env = std::getenv("TIEGCM_DATA");
      env != nullptr && env[0] != '\0') {
    return env;
  }
  if (const char* home = std::getenv("HOME"); home != nullptr) {
    return std::filesystem::path(home) / "data" / "TIEGCM-Data";
  }
  return {};
}

TEST(GswmCalendar, MonthMidpointUsesThatMonth) {
  const tiegcm::GswmClimatology c = Synthetic();
  // Day-of-year 15 is mid-January; day-of-year 74 is mid-March.
  auto jan = tiegcm::InterpolateGswm(c, 15, 0, 0, 0);
  auto mar = tiegcm::InterpolateGswm(c, 74, 0, 0, 0);
  ASSERT_TRUE(jan.has_value()) << jan.error();
  ASSERT_TRUE(mar.has_value()) << mar.error();
  EXPECT_DOUBLE_EQ(jan->z[0], Tag(0, 1, 0, 0));
  EXPECT_DOUBLE_EQ(mar->tn[kNlon + 1], Tag(0, 3, 1, 1) + 0.25);
}

TEST(GswmCalendar, HourAndMonthFractions) {
  const tiegcm::GswmClimatology c = Synthetic();
  auto hour = tiegcm::InterpolateGswm(c, 15, 3, 30, 0);
  ASSERT_TRUE(hour.has_value()) << hour.error();
  EXPECT_DOUBLE_EQ(hour->z[0], Lerp(Tag(3, 1, 0, 0), Tag(4, 1, 0, 0), 0.5));

  // The hour after 23 UT is still 0 UT of the same month.
  auto wrap = tiegcm::InterpolateGswm(c, 15, 23, 30, 0);
  ASSERT_TRUE(wrap.has_value()) << wrap.error();
  EXPECT_DOUBLE_EQ(wrap->un[0],
                   Lerp(Tag(23, 1, 0, 0), Tag(0, 1, 0, 0), 0.5) + 0.5);

  // Day-of-year 1: mid-December to mid-January, dayint = 365-349+1 = 17, span = 31 days.
  auto jan1 = tiegcm::InterpolateGswm(c, 1, 0, 0, 0);
  ASSERT_TRUE(jan1.has_value()) << jan1.error();
  EXPECT_DOUBLE_EQ(jan1->z[0],
                   Lerp(Tag(0, 12, 0, 0), Tag(0, 1, 0, 0), 17.0 / 31.0));

  // Day-of-year 89: March 74 to April 105, dayint = 15.
  auto day89 = tiegcm::InterpolateGswm(c, 89, 0, 0, 0);
  ASSERT_TRUE(day89.has_value()) << day89.error();
  EXPECT_DOUBLE_EQ(day89->vn[1],
                   Lerp(Tag(0, 3, 0, 1), Tag(0, 4, 0, 1), 15.0 / 31.0) + 0.75);
}

TEST(GswmCalendar, RejectsOutOfRangeDay) {
  const tiegcm::GswmClimatology c = Synthetic();
  EXPECT_FALSE(tiegcm::InterpolateGswm(c, 0, 0, 0, 0).has_value());
  EXPECT_FALSE(tiegcm::InterpolateGswm(c, 366, 0, 0, 0).has_value());
}

TEST(GswmGrid, PeriodicColumnsMatchFortranHalo) {
  tiegcm::GswmSample sample;
  sample.nlon = 4;
  sample.nlat = 2;
  sample.z.resize(8);
  sample.tn.resize(8);
  sample.un.resize(8);
  sample.vn.resize(8);
  for (int j = 0; j < 2; ++j) {
    for (int i = 0; i < 4; ++i) sample.z[j * 4 + i] = 10.0 * j + i + 1;
  }
  sample.tn = sample.z;
  sample.un = sample.z;
  sample.vn = sample.z;
  const tiegcm::GswmModelField model = tiegcm::PlaceGswmOnModelGrid(sample);
  ASSERT_EQ(model.nlonp4, 8);
  // File longitudes 1..4 -> model longitudes 3..6.
  EXPECT_DOUBLE_EQ(model.z[2], 1.0);
  EXPECT_DOUBLE_EQ(model.z[5], 4.0);
  // 1,2 <- nlon+1, nlon+2 (file longitudes 3,4); 7,8 <- 3,4 (file longitudes 1,2).
  EXPECT_DOUBLE_EQ(model.z[0], model.z[4]);
  EXPECT_DOUBLE_EQ(model.z[1], model.z[5]);
  EXPECT_DOUBLE_EQ(model.z[6], model.z[2]);
  EXPECT_DOUBLE_EQ(model.z[7], model.z[3]);
  EXPECT_DOUBLE_EQ(model.z[0], 3.0);
  EXPECT_DOUBLE_EQ(model.z[7], 2.0);
}

TEST(LowerBoundary, AddsTidesOntoBackground) {
  tiegcm::GswmModelField a;
  tiegcm::GswmModelField b;
  a.nlonp4 = b.nlonp4 = 5;
  a.nlat = b.nlat = 1;
  a.tn = {1, 0, 0, 0, 0};
  a.un = {2, 0, 0, 0, 0};
  a.vn = {3, 0, 0, 0, 0};
  a.z = {4, 0, 0, 0, 0};
  b.tn = {10, 0, 0, 0, 0};
  b.un = {20, 0, 0, 0, 0};
  b.vn = {30, 0, 0, 0, 0};
  b.z = {40, 0, 0, 0, 0};
  auto out = tiegcm::AssembleLowerBoundary(5, 1, {a, b});
  ASSERT_TRUE(out.has_value()) << out.error();
  EXPECT_DOUBLE_EQ(out->tn[0], tiegcm::kLowerBoundaryTemperature + 11.0);
  EXPECT_DOUBLE_EQ(out->un[0], 22.0);
  EXPECT_DOUBLE_EQ(out->vn[0], 33.0);
  EXPECT_DOUBLE_EQ(out->z[0], tiegcm::LowerBoundaryGeopotential() + 44.0);
  EXPECT_DOUBLE_EQ(out->tn[1], tiegcm::kLowerBoundaryTemperature);
}

TEST(GswmFile, DiurnalFileMatchesCalendarAndUnits) {
  const std::filesystem::path path =
      DataRoot() / "boundary_files" / "GSWM" / "gswm_diurn_2.5d_99km.nc";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "缺少 " << path;

  auto grid = tiegcm::testing::LoadOneDayGrid();
  ASSERT_TRUE(grid.has_value()) << grid.error();
  auto clim = tiegcm::LoadGswm(path, grid->Nlon(), grid->Nlat());
  ASSERT_TRUE(clim.has_value()) << clim.error();
  EXPECT_EQ(clim->nlon, 144);
  EXPECT_EQ(clim->nlat, 72);

  tiegcm::testing::NetcdfFile file(path);
  ASSERT_TRUE(file.Ok()) << file.Error();
  auto raw = tiegcm::testing::ReadDoubleVariable(file, "Z");
  ASSERT_TRUE(raw.has_value()) << raw.error();

  auto jan = tiegcm::InterpolateGswm(*clim, 15, 0, 0, 0);
  ASSERT_TRUE(jan.has_value()) << jan.error();
  // First point of Jan 0 UT: file is in meters, converted to centimeters on load.
  EXPECT_DOUBLE_EQ(jan->z[0], (*raw)[0] * 100.0);

  // Day-of-year 81, 0 UT: March to April, weight 7/31. Z multiplied by 100.
  constexpr int kHour = 0;
  constexpr int kMarch = 2;
  constexpr int kApril = 3;
  constexpr int kNlat = 72;
  constexpr int kNlon = 144;
  const std::size_t mar =
      ((static_cast<std::size_t>(kHour) * 12 + kMarch) * kNlat) * kNlon;
  const std::size_t apr =
      ((static_cast<std::size_t>(kHour) * 12 + kApril) * kNlat) * kNlon;
  auto day81 = tiegcm::InterpolateGswm(*clim, 81, 0, 0, 0);
  ASSERT_TRUE(day81.has_value()) << day81.error();
  double rel = 0.0;
  for (int j = 0; j < kNlat; j += 11) {
    for (int i = 0; i < kNlon; i += 13) {
      const std::size_t id = static_cast<std::size_t>(j) * kNlon + i;
      const double expect =
          Lerp((*raw)[mar + id], (*raw)[apr + id], 7.0 / 31.0) * 100.0;
      rel = std::max(
          rel, std::fabs(day81->z[id] - expect) / (1.0 + std::fabs(expect)));
    }
  }
  EXPECT_LT(rel, 1.0e-12);

  const tiegcm::GswmModelField model = tiegcm::PlaceGswmOnModelGrid(*day81);
  EXPECT_EQ(model.nlonp4, grid->Nlonp4());
  EXPECT_DOUBLE_EQ(model.z[0], model.z[static_cast<std::size_t>(grid->Nlon())]);
  EXPECT_DOUBLE_EQ(model.z[grid->Nlon() + 2], model.z[2]);
}

TEST(GswmFile, OneDayBoundarySetMatchesTheGrid) {
  const std::filesystem::path root = DataRoot() / "boundary_files" / "GSWM";
  const char* names[] = {"gswm_diurn_2.5d_99km.nc", "gswm_semi_2.5d_99km.nc",
                         "gswm_nonmig_diurn_2.5d_99km.nc",
                         "gswm_nonmig_semi_2.5d_99km.nc"};
  if (!std::filesystem::exists(root / names[0]))
    GTEST_SKIP() << "缺少 " << root;
  auto grid = tiegcm::testing::LoadOneDayGrid();
  ASSERT_TRUE(grid.has_value()) << grid.error();
  for (const char* name : names) {
    auto clim = tiegcm::LoadGswm(root / name, grid->Nlon(), grid->Nlat());
    ASSERT_TRUE(clim.has_value()) << name << ": " << clim.error();
    EXPECT_EQ(clim->nlon, 144) << name;
    EXPECT_EQ(clim->nlat, 72) << name;
  }
}

TEST(HeliumCoefs, LoadsDoubleResolutionTable) {
  const std::filesystem::path path = DataRoot() / "he_coefs_dres.nc";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "缺少 " << path;

  auto coefs = tiegcm::LoadHeliumCoefs(path);
  ASSERT_TRUE(coefs.has_value()) << coefs.error();
  EXPECT_EQ(coefs->nlat, 72);
  EXPECT_EQ(coefs->nlon, 144);
  EXPECT_NEAR(coefs->glat_deg.front(), -88.75, 1.0e-12);
  EXPECT_NEAR(coefs->glat_deg.back(), 88.75, 1.0e-12);
  EXPECT_DOUBLE_EQ(coefs->glon_deg.front(), -180.0);
  EXPECT_DOUBLE_EQ(coefs->glon_deg.back(), 177.5);

  tiegcm::testing::NetcdfFile file(path);
  ASSERT_TRUE(file.Ok()) << file.Error();
  auto pmn = tiegcm::testing::ReadDoubleVariable(file, "pmn");
  auto zmn = tiegcm::testing::ReadDoubleVariable(file, "zmn");
  ASSERT_TRUE(pmn.has_value()) << pmn.error();
  ASSERT_TRUE(zmn.has_value()) << zmn.error();
  ASSERT_EQ(coefs->pmn.size(), pmn->size());
  EXPECT_DOUBLE_EQ(coefs->pmn[0], (*pmn)[0]);
  EXPECT_DOUBLE_EQ(coefs->pmn.back(), pmn->back());
  EXPECT_DOUBLE_EQ(coefs->zmn[pmn->size() / 2], (*zmn)[pmn->size() / 2]);
}

TEST(ImfIndex, InterpolatesHoldsAndClampsToTheLastSample) {
  const std::vector<tiegcm::TimedValue> series{{100, 1.0}, {200, 3.0}};
  auto mid = tiegcm::InterpIndex(series, 150, true);
  ASSERT_TRUE(mid.has_value()) << mid.error();
  EXPECT_DOUBLE_EQ(*mid, 2.0);
  auto held = tiegcm::InterpIndex(series, 150, false);
  ASSERT_TRUE(held.has_value());
  EXPECT_DOUBLE_EQ(*held, 1.0);
  auto after = tiegcm::InterpIndex(series, 250, true);
  ASSERT_TRUE(after.has_value());
  EXPECT_DOUBLE_EQ(*after, 3.0);
  auto before = tiegcm::InterpIndex(series, 50, true);
  EXPECT_FALSE(before.has_value());
  auto exact = tiegcm::InterpIndex(series, 200, true);
  ASSERT_TRUE(exact.has_value());
  EXPECT_DOUBLE_EQ(*exact, 3.0);
}

TEST(KpDerivedIndex, MatchesAdvanceDotF) {
  // hp_from_kp / ctpoten_from_kp from advance.F:292-302.
  EXPECT_DOUBLE_EQ(tiegcm::HpFromKp(3.0), 16.82 * std::exp(0.32 * 3.0) - 4.86);
  EXPECT_DOUBLE_EQ(tiegcm::HpFromKp(8.0), 226.565);
  EXPECT_DOUBLE_EQ(tiegcm::CtpotenFromKp(3.0), 67.2);
  EXPECT_DOUBLE_EQ(tiegcm::CtpotenFromKp(0.0), 15.0);
}

TEST(ImfPower, MatchesEmeryFormula) {
  EXPECT_DOUBLE_EQ(tiegcm::HpFromBzSwvel(-2.0, 400.0), 36.4);
  EXPECT_DOUBLE_EQ(tiegcm::HpFromBzSwvel(1.0, 400.0), 20.0);
  EXPECT_DOUBLE_EQ(tiegcm::HpFromBzSwvel(0.0, 200.0), 5.0);
}

TEST(ImfFile, Day81Of2002MatchesTheNode) {
  const std::filesystem::path path =
      DataRoot() / "boundary_files" / "IMF" / "imf_OMNI_2002001-2002365.nc";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "缺少 " << path;
  auto table = tiegcm::LoadImf(path);
  ASSERT_TRUE(table.has_value()) << table.error();
  tiegcm::ImfNeed need;
  need.by = true;
  need.bz = true;
  auto at_node = tiegcm::SampleImf(*table, 2002, 81, 0, need);
  ASSERT_TRUE(at_node.has_value()) << at_node.error();
  EXPECT_NEAR(at_node->by, -6.741, 1.0e-9);
  auto half = tiegcm::SampleImf(*table, 2002, 81, 30, need);
  ASSERT_TRUE(half.has_value()) << half.error();
  EXPECT_NEAR(half->by, 0.5 * (-6.741 + -6.796), 1.0e-9);
  auto outside = tiegcm::SampleImf(*table, 2001, 81, 0, need);
  EXPECT_FALSE(outside.has_value());
}

// get_soldata from soldata.F (in-memory table, no file I/O): bracket lookup, per-band linear
// interpolation, skipping zero spectra on both sides, out-of-range rejection. yfrac uses 2002 (non-leap, /365).
tiegcm::SeeTable SyntheticSee() {
  tiegcm::SeeTable table;
  table.ndate = 3;
  table.nwave = tiegcm::SeeTable::kBins;
  table.date = {2002080, 2002081, 2002082};
  table.yfrac = {2002.0 + 79.0 / 365.0, 2002.0 + 80.0 / 365.0,
                 2002.0 + 81.0 / 365.0};
  table.spflux.assign(37 * 3, 0.0);
  for (int w = 0; w < 37; ++w) {
    for (int d = 0; d < 3; ++d) {
      table.spflux[static_cast<std::size_t>(d) * 37 + w] = 1000.0 * (d + 1) + w;
    }
  }
  return table;
}

TEST(SeeTable, SampleInterpolatesInsideTheBracket) {
  const tiegcm::SeeTable table = SyntheticSee();
  // day 81 00:00 falls exactly on the second date: take the whole column without interpolation.
  auto at_node = tiegcm::SampleSee(table, 2002, 81, 0);
  ASSERT_TRUE(at_node.has_value()) << at_node.error();
  EXPECT_DOUBLE_EQ((*at_node)[0], 2000.0);
  EXPECT_DOUBLE_EQ((*at_node)[36], 2036.0);
  // day 81 12:00 falls halfway between the second and third dates: average the two columns.
  auto half = tiegcm::SampleSee(table, 2002, 81, 43200);
  ASSERT_TRUE(half.has_value()) << half.error();
  EXPECT_DOUBLE_EQ((*half)[0], 2500.0);
  EXPECT_DOUBLE_EQ((*half)[36], 2536.0);
  // Out-of-range rejection (shutdown in soldata.F).
  EXPECT_FALSE(tiegcm::SampleSee(table, 2002, 79, 0).has_value());
  EXPECT_FALSE(tiegcm::SampleSee(table, 2002, 83, 0).has_value());
}

TEST(SeeTable, SampleSkipsZeroSpectraOnBothSides) {
  tiegcm::SeeTable table = SyntheticSee();
  // Zero out the middle column: day 81 can still interpolate from the non-zero columns on both sides.
  for (int w = 0; w < 37; ++w)
    table.spflux[static_cast<std::size_t>(37) + w] = 0.0;
  auto mid = tiegcm::SampleSee(table, 2002, 81, 0);
  ASSERT_TRUE(mid.has_value()) << mid.error();
  // Bracket is [d0, d2], iyfrac is yfrac[1]: (1000+w) + (3000+w-1000-w) * 0.5.
  EXPECT_DOUBLE_EQ((*mid)[0], 2000.0);
  // Reject when both sides are all zero.
  for (int w = 0; w < 37; ++w) table.spflux[static_cast<std::size_t>(w)] = 0.0;
  EXPECT_FALSE(tiegcm::SampleSee(table, 2002, 81, 0).has_value());
}

TEST(SeeTable, SampleRejectsBadBinCount) {
  tiegcm::SeeTable table = SyntheticSee();
  table.nwave = 5;
  EXPECT_FALSE(tiegcm::SampleSee(table, 2002, 81, 0).has_value());
}

TEST(SeeTable, LeapYearUses366Days) {
  // 2004 is a leap year: year%4 branch in soldata.F:236-240.
  tiegcm::SeeTable table;
  table.ndate = 2;
  table.nwave = tiegcm::SeeTable::kBins;
  table.date = {2004080, 2004081};
  table.yfrac = {2004.0 + 79.0 / 366.0, 2004.0 + 80.0 / 366.0};
  table.spflux.assign(37 * 2, 0.0);
  for (int w = 0; w < 37; ++w) {
    table.spflux[static_cast<std::size_t>(w)] = 1.0;
    table.spflux[static_cast<std::size_t>(37) + w] = 3.0;
  }
  auto at_node = tiegcm::SampleSee(table, 2004, 81, 0);
  ASSERT_TRUE(at_node.has_value()) << at_node.error();
  EXPECT_DOUBLE_EQ((*at_node)[0], 3.0);
}

// LoadSee file semantics: dimension names, consistency checks, C-order indexing, and "use only istruct=1".
// Set nstruct=2 and fill the second structure with trap values; loaded results must not include it.
TEST(SeeTable, LoadReadsFirstStructureAndSamples) {
  using tiegcm::testing::ScratchDir;
  const std::filesystem::path path = ScratchDir() / "see_synthetic.nc";
  std::remove(path.c_str());
  int ncid = -1;
  // Reference file is NetCDF-4 (unlimited dim need not be first); classic format disallows trailing unlimited dim.
  ASSERT_EQ(nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid), NC_NOERR);
  int dim_date = -1, dim_ut = -1, dim_yf = -1, dim_w1 = -1, dim_w2 = -1,
      dim_s1 = -1, dim_s2 = -1, dim_struct = -1;
  ASSERT_EQ(nc_def_dim(ncid, "dim1_DATE", 3, &dim_date), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "dim1_UTTIME", 3, &dim_ut), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "dim1_YFRAC", 3, &dim_yf), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "dim1_WAVE1", 37, &dim_w1), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "dim1_WAVE2", 37, &dim_w2), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "dim1_SP_FLUX", 37, &dim_s1), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "dim2_SP_FLUX", 3, &dim_s2), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "nstruct", NC_UNLIMITED, &dim_struct), NC_NOERR);
  const int date_dims[1] = {dim_date};
  const int yf_dims[2] = {dim_yf, dim_struct};
  const int sp_dims[3] = {dim_s1, dim_s2, dim_struct};
  int var_date = -1, var_yf = -1, var_sp = -1;
  ASSERT_EQ(nc_def_var(ncid, "DATE", NC_INT, 1, date_dims, &var_date),
            NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "YFRAC", NC_DOUBLE, 2, yf_dims, &var_yf),
            NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "SP_FLUX", NC_DOUBLE, 3, sp_dims, &var_sp),
            NC_NOERR);
  ASSERT_EQ(nc_enddef(ncid), NC_NOERR);
  const int dates[3] = {2002080, 2002081, 2002082};
  ASSERT_EQ(nc_put_var_int(ncid, var_date, dates), NC_NOERR);
  // File bytes must be in Fortran order (F77 whole-array read is a linear copy, see see.cc): element
  // (d,s) is at linear[d + ndate*s]. Column 0 is 2002 day 80/81/82; column 1 is a trap.
  double yfrac[6];
  for (int d = 0; d < 3; ++d) {
    yfrac[d + 0] = 2002.0 + (79.0 + d) / 365.0;
    yfrac[d + 3] = 1900.0;
  }
  // With a trailing unlimited dim, whole-array put_var does not extend records (reproduced in nc_test.cc above),
  // so write with explicit counts via vara; real SEE files already carry records and are unaffected.
  const std::size_t ystart[2] = {0, 0};
  const std::size_t ycount[2] = {3, 2};
  ASSERT_EQ(nc_put_vara_double(ncid, var_yf, ystart, ycount, yfrac), NC_NOERR);
  // SP_FLUX (w,d,s) at linear[w + 37*d + 111*s]: structure 0 is
  // 1000*(d+1)+w, structure 1 is a trap.
  double sp[37 * 3 * 2];
  for (int w = 0; w < 37; ++w) {
    for (int d = 0; d < 3; ++d) {
      sp[w + 37 * d + 0] = 1000.0 * (d + 1) + w;
      sp[w + 37 * d + 111] = -1.0;
    }
  }
  const std::size_t sstart[3] = {0, 0, 0};
  const std::size_t scount[3] = {37, 3, 2};
  ASSERT_EQ(nc_put_vara_double(ncid, var_sp, sstart, scount, sp), NC_NOERR);
  ASSERT_EQ(nc_close(ncid), NC_NOERR);

  auto table = tiegcm::LoadSee(path);
  ASSERT_TRUE(table.has_value()) << table.error();
  EXPECT_EQ(table->ndate, 3);
  EXPECT_EQ(table->nwave, 37);
  auto at_node = tiegcm::SampleSee(*table, 2002, 81, 0);
  ASSERT_TRUE(at_node.has_value()) << at_node.error();
  EXPECT_DOUBLE_EQ((*at_node)[0], 2000.0);
  EXPECT_DOUBLE_EQ((*at_node)[36], 2036.0);
}

// Double-precision (-fdefault-real-8) eclipse.F90 reference. Factor is 1 on non-eclipse days;
// 1999-08-11 at 47°N, 2°E, 10.5 UT lies inside the eclipse path.
TEST(EclipseCatalog, MatchesFortranOnAndOffThePath) {
  const std::filesystem::path path = DataRoot() / "eclipse_list.nc";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "缺少 " << path;
  auto catalog = tiegcm::EclipseCatalog::Load(path);
  ASSERT_TRUE(catalog.has_value()) << catalog.error();
  catalog->Select(2002, 3, 22);
  EXPECT_FALSE(catalog->HasEclipse());
  const tiegcm::EclipseMask none =
      catalog->Mask(45.0, 2.0, 300.0, 10.5, 10.633333333333333);
  EXPECT_DOUBLE_EQ(none.magnitude, 0.0);
  EXPECT_DOUBLE_EQ(none.factor, 1.0);

  catalog->Select(1999, 8, 11);
  ASSERT_TRUE(catalog->HasEclipse());
  const tiegcm::EclipseMask aug11 =
      catalog->Mask(47.0, 2.0, 300.0, 10.5, 10.633333333333333);
  EXPECT_DOUBLE_EQ(aug11.magnitude, 8.6859942828633518e-1);
  EXPECT_DOUBLE_EQ(aug11.factor, 3.3703789020791808e-1);
  const tiegcm::EclipseMask equator =
      catalog->Mask(0.0, 0.0, 300.0, 12.0, 12.0);
  EXPECT_NEAR(equator.magnitude, 0.0, 1.0e-6);
  EXPECT_NEAR(equator.factor, 1.0, 1.0e-6);
}

// getgpi from gpi.F. Day 81 of 2002 is inside the table; noon uses no interpolation, while midnight
// and 06:00 use linear interpolation of timeterp and 3-hourly Kp. Values from double-precision Fortran.
TEST(GpiTable, Day81Of2002MatchesFortran) {
  const std::filesystem::path path =
      DataRoot() / "boundary_files" / "GPI" / "gpi_1960001-2026009.nc";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "缺少 " << path;
  auto table = tiegcm::GpiTable::Load(path);
  ASSERT_TRUE(table.has_value()) << table.error();
  tiegcm::GpiNeed need;
  need.f107 = true;
  need.f107a = true;
  need.power = true;
  need.ctpoten = true;
  auto noon = table->Sample(2002, 81, 12 * 3600, need);
  ASSERT_TRUE(noon.has_value()) << noon.error();
  EXPECT_DOUBLE_EQ(noon->f107, 1.7159999999999999e+02);
  EXPECT_DOUBLE_EQ(noon->f107a, 1.8798518518518520e+02);
  EXPECT_DOUBLE_EQ(noon->power, 2.0912000599673366e+01);
  EXPECT_DOUBLE_EQ(noon->ctpoten, 3.6425077799999997e+01);
  EXPECT_DOUBLE_EQ(noon->fkp, 1.3334999999999999e+00);
  auto midnight = table->Sample(2002, 81, 0, need);
  ASSERT_TRUE(midnight.has_value()) << midnight.error();
  EXPECT_DOUBLE_EQ(midnight->f107, 1.7206874999999999e+02);
  EXPECT_DOUBLE_EQ(midnight->f107a, 1.8822083333333333e+02);
  EXPECT_DOUBLE_EQ(midnight->power, 2.8789851888305257e+01);
  EXPECT_DOUBLE_EQ(midnight->ctpoten, 5.1261711199999993e+01);
  EXPECT_DOUBLE_EQ(midnight->fkp, 2.1669999999999998e+00);
  auto six = table->Sample(2002, 81, 21600, need);
  ASSERT_TRUE(six.has_value()) << six.error();
  EXPECT_DOUBLE_EQ(six->f107, 1.7171640625000001e+02);
  EXPECT_DOUBLE_EQ(six->f107a, 1.8810594135802472e+02);
  EXPECT_DOUBLE_EQ(six->power, 3.2573598417243311e+01);
  EXPECT_DOUBLE_EQ(six->ctpoten, 5.7500000000000000e+01);
  EXPECT_DOUBLE_EQ(six->fkp, 2.5000000000000000e+00);
  tiegcm::GpiNeed none;
  auto skipped = table->Sample(2002, 81, 0, none);
  ASSERT_TRUE(skipped.has_value());
  EXPECT_DOUBLE_EQ(skipped->f107, 0.0);
  EXPECT_DOUBLE_EQ(skipped->power, 0.0);
}

// Longitude wrap-around, interp3d, and linear time blending from nudge.F90. Values from
// double-precision Fortran interp_module; file values are float32.
TEST(NudgeSession, WrappedInterpolationMatchesFortran) {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "tiegcm_nudge_test.nc";
  int ncid = -1;
  ASSERT_EQ(nc_create(path.c_str(), NC_CLOBBER, &ncid), NC_NOERR);
  int lon_dim = 0;
  int lat_dim = 0;
  int lev_dim = 0;
  int ilev_dim = 0;
  int time_dim = 0;
  ASSERT_EQ(nc_def_dim(ncid, "lon", 4, &lon_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "lat", 3, &lat_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "lev", 3, &lev_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "ilev", 3, &ilev_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "time", 2, &time_dim), NC_NOERR);
  int dim1[1] = {lon_dim};
  int var = 0;
  const auto define1 = [&](const char* name, int dim, nc_type type) {
    int id = 0;
    const int dims[1] = {dim};
    EXPECT_EQ(nc_def_var(ncid, name, type, 1, dims, &id), NC_NOERR);
    return id;
  };
  (void)dim1;
  const int lon_id = define1("lon", lon_dim, NC_DOUBLE);
  const int lat_id = define1("lat", lat_dim, NC_DOUBLE);
  const int lev_id = define1("lev", lev_dim, NC_DOUBLE);
  const int ilev_id = define1("ilev", ilev_dim, NC_DOUBLE);
  const int date_id = define1("date", time_dim, NC_INT);
  const int sec_id = define1("datesec", time_dim, NC_INT);
  const int dims4[4] = {lon_dim, lat_dim, lev_dim, time_dim};
  ASSERT_EQ(nc_def_var(ncid, "TN", NC_FLOAT, 4, dims4, &var), NC_NOERR);
  ASSERT_EQ(nc_enddef(ncid), NC_NOERR);
  const double lon[4] = {0, 90, 180, 270};
  const double lat[3] = {-45, 0, 45};
  const double lev[3] = {-7, -6.5, -6};
  const int date[2] = {20020321, 20020321};
  const int sec[2] = {0, 3600};
  ASSERT_EQ(nc_put_var_double(ncid, lon_id, lon), NC_NOERR);
  ASSERT_EQ(nc_put_var_double(ncid, lat_id, lat), NC_NOERR);
  ASSERT_EQ(nc_put_var_double(ncid, lev_id, lev), NC_NOERR);
  ASSERT_EQ(nc_put_var_double(ncid, ilev_id, lev), NC_NOERR);
  ASSERT_EQ(nc_put_var_int(ncid, date_id, date), NC_NOERR);
  ASSERT_EQ(nc_put_var_int(ncid, sec_id, sec), NC_NOERR);
  std::vector<float> tn(static_cast<std::size_t>(4 * 3 * 3 * 2));
  for (int t = 0; t < 2; ++t) {
    for (int k = 0; k < 3; ++k) {
      for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 4; ++i) {
          tn[static_cast<std::size_t>(((i * 3 + j) * 3 + k) * 2 + t)] =
              static_cast<float>(100 + (i + 1) + 10 * (j + 1) + 0.5 * (k + 1) +
                                 7 * t);
        }
      }
    }
  }
  ASSERT_EQ(nc_put_var_float(ncid, var, tn.data()), NC_NOERR);
  ASSERT_EQ(nc_close(ncid), NC_NOERR);

  tiegcm::NudgeSpec spec;
  spec.files = {path};
  spec.fields.push_back({"TN", true, true});
  spec.start_year = 2002;
  spec.start_day = 80;
  spec.zibot = -7;
  spec.sponge_lev = 1;
  spec.alpha = 1;
  tiegcm::NudgeAxes axes;
  axes.lon0 = 1;
  axes.lon1 = 2;
  axes.lat0 = 1;
  axes.lat1 = 2;
  axes.nlevp1 = 1;
  axes.glon0 = {0, 45, 90};
  axes.glat = {0, -22.5, 0};
  axes.zpmid = {0, -6.75};
  axes.zpint = {0, -7};
  auto session = tiegcm::NudgeSession::Open(spec, axes);
  ASSERT_TRUE(session.has_value()) << session.error();
  ASSERT_TRUE(session->Prepare(0).has_value());
  const tiegcm::NudgeSample lower = session->Lower("TN", 1, 1, 0.0);
  EXPECT_TRUE(lower.applied);
  EXPECT_DOUBLE_EQ(lower.value, 1.1700000000000000e+02);
  const tiegcm::NudgeSample volume = session->Volume("TN", 1, 1, 1, 0.0);
  EXPECT_TRUE(volume.applied);
  EXPECT_DOUBLE_EQ(volume.value, 9.1314391815122221e+01);
  ASSERT_TRUE(session->Prepare(1800).has_value());
  const tiegcm::NudgeSample later = session->Lower("TN", 1, 1, 0.0);
  EXPECT_DOUBLE_EQ(later.value, 1.2050000000000000e+02);
  std::filesystem::remove(path);
}

// Dimension order is Fortran (lon, lat, time). Values written in (i*nlat+j)*ntime+t order.
void WriteSaber(const std::filesystem::path& path, bool missing) {
  int ncid = -1;
  ASSERT_EQ(nc_create(path.c_str(), NC_CLOBBER, &ncid), NC_NOERR);
  int lon_dim = 0;
  int lat_dim = 0;
  int time_dim = 0;
  ASSERT_EQ(nc_def_dim(ncid, "lon", 2, &lon_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "lat", 2, &lat_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "time", 3, &time_dim), NC_NOERR);
  const int dims[3] = {lon_dim, lat_dim, time_dim};
  int temp = 0;
  int height = 0;
  int year = 0;
  int day = 0;
  int hour = 0;
  ASSERT_EQ(nc_def_var(ncid, "T", NC_DOUBLE, 3, dims, &temp), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "Z", NC_DOUBLE, 3, dims, &height), NC_NOERR);
  const double missing_value = 999.0;
  if (missing) {
    ASSERT_EQ(nc_put_att_double(ncid, temp, "missing_data", NC_DOUBLE, 1,
                                &missing_value),
              NC_NOERR);
  }
  const char* kelvin = "deg K";
  const char* km = "km";
  ASSERT_EQ(nc_put_att_text(ncid, temp, "units", 5, kelvin), NC_NOERR);
  ASSERT_EQ(nc_put_att_text(ncid, height, "units", 2, km), NC_NOERR);
  const int one[1] = {time_dim};
  ASSERT_EQ(nc_def_var(ncid, "year", NC_INT, 1, one, &year), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "day", NC_INT, 1, one, &day), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "hour", NC_INT, 1, one, &hour), NC_NOERR);
  ASSERT_EQ(nc_enddef(ncid), NC_NOERR);
  double temperature[2 * 2 * 3];
  double geopotential[2 * 2 * 3];
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      for (int t = 0; t < 3; ++t) {
        const std::size_t index = (static_cast<std::size_t>(i) * 2 + j) * 3 + t;
        temperature[index] = 10.0 * (t + 1) + i + 3.0 * j;
        geopotential[index] = t + 1;
      }
    }
  }
  if (missing) temperature[0] = 999.0;
  const int years[3] = {2002, 2002, 2002};
  const int days[3] = {80, 80, 81};
  const int hours[3] = {0, 12, 0};
  ASSERT_EQ(nc_put_var_double(ncid, temp, temperature), NC_NOERR);
  ASSERT_EQ(nc_put_var_double(ncid, height, geopotential), NC_NOERR);
  ASSERT_EQ(nc_put_var_int(ncid, year, years), NC_NOERR);
  ASSERT_EQ(nc_put_var_int(ncid, day, days), NC_NOERR);
  ASSERT_EQ(nc_put_var_int(ncid, hour, hours), NC_NOERR);
  ASSERT_EQ(nc_close(ncid), NC_NOERR);
}

// finterp1 in saber_tidi.F always returns the right-bracket sample. 2002-080 06:00 is closer to 00:00,
// yet still returns the 12:00 frame; exact 00:00 behaves the same. Values match double-precision Fortran.
TEST(SaberSeries, RightBracketMatchesFortran) {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "tiegcm_saber_test.nc";
  WriteSaber(path, false);
  const tiegcm::ModelTime start{80, 0, 0, 0};
  const tiegcm::ModelTime stop{81, 0, 0, 0};
  auto series = tiegcm::SaberSeries::Load(path, 2, 2, 2002, start, stop);
  ASSERT_TRUE(series.has_value()) << series.error();
  auto noonish = series->At(2002, tiegcm::ModelTime{80, 6, 0, 0});
  ASSERT_TRUE(noonish.has_value()) << noonish.error();
  auto node = series->At(2002, tiegcm::ModelTime{80, 0, 0, 0});
  ASSERT_TRUE(node.has_value()) << node.error();
  auto later = series->At(2002, tiegcm::ModelTime{80, 13, 0, 0});
  ASSERT_TRUE(later.has_value()) << later.error();
  const auto at = [](const tiegcm::GswmModelField& field, int j, int i) {
    return field.tn[static_cast<std::size_t>(j) * field.nlonp4 + i];
  };
  EXPECT_DOUBLE_EQ(at(*noonish, 1, 3), 24.0);
  EXPECT_DOUBLE_EQ(at(*node, 1, 3), 24.0);
  EXPECT_DOUBLE_EQ(at(*later, 1, 3), 34.0);
  EXPECT_DOUBLE_EQ(at(*noonish, 1, 0), 23.0);
  EXPECT_DOUBLE_EQ(noonish->z[static_cast<std::size_t>(1) * 6 + 3], 2.0e5);
  EXPECT_DOUBLE_EQ(later->z[static_cast<std::size_t>(1) * 6 + 3], 3.0e5);
  EXPECT_DOUBLE_EQ(noonish->un[8], 0.0);
  std::filesystem::remove(path);
}

TEST(SaberSeries, MissingDataIsRejected) {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "tiegcm_saber_missing.nc";
  WriteSaber(path, true);
  auto series = tiegcm::SaberSeries::Load(path, 2, 2, 2002,
                                          tiegcm::ModelTime{80, 0, 0, 0},
                                          tiegcm::ModelTime{81, 0, 0, 0});
  EXPECT_FALSE(series.has_value());
  std::filesystem::remove(path);
}

TEST(TidiSeries, MetersBecomeCentimeters) {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "tiegcm_tidi_test.nc";
  int ncid = -1;
  ASSERT_EQ(nc_create(path.c_str(), NC_CLOBBER, &ncid), NC_NOERR);
  int lon_dim = 0;
  int lat_dim = 0;
  int time_dim = 0;
  ASSERT_EQ(nc_def_dim(ncid, "lon", 2, &lon_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "lat", 2, &lat_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "time", 3, &time_dim), NC_NOERR);
  const int dims[3] = {lon_dim, lat_dim, time_dim};
  int zonal = 0;
  int meridional = 0;
  ASSERT_EQ(nc_def_var(ncid, "U", NC_DOUBLE, 3, dims, &zonal), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "V", NC_DOUBLE, 3, dims, &meridional), NC_NOERR);
  const char* units = "m/s";
  ASSERT_EQ(nc_put_att_text(ncid, zonal, "units", 3, units), NC_NOERR);
  ASSERT_EQ(nc_put_att_text(ncid, meridional, "units", 3, units), NC_NOERR);
  const int one[1] = {time_dim};
  int year = 0;
  int day = 0;
  int hour = 0;
  ASSERT_EQ(nc_def_var(ncid, "year", NC_INT, 1, one, &year), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "day", NC_INT, 1, one, &day), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "hour", NC_INT, 1, one, &hour), NC_NOERR);
  ASSERT_EQ(nc_enddef(ncid), NC_NOERR);
  double zonal_wind[12];
  double meridional_wind[12];
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      for (int t = 0; t < 3; ++t) {
        const std::size_t index = (static_cast<std::size_t>(i) * 2 + j) * 3 + t;
        zonal_wind[index] = 1.0 * (t + 1) + 0.5 * i;
        meridional_wind[index] = 2.0 * (t + 1);
      }
    }
  }
  const int years[3] = {2002, 2002, 2002};
  const int days[3] = {80, 80, 81};
  const int hours[3] = {0, 12, 0};
  ASSERT_EQ(nc_put_var_double(ncid, zonal, zonal_wind), NC_NOERR);
  ASSERT_EQ(nc_put_var_double(ncid, meridional, meridional_wind), NC_NOERR);
  ASSERT_EQ(nc_put_var_int(ncid, year, years), NC_NOERR);
  ASSERT_EQ(nc_put_var_int(ncid, day, days), NC_NOERR);
  ASSERT_EQ(nc_put_var_int(ncid, hour, hours), NC_NOERR);
  ASSERT_EQ(nc_close(ncid), NC_NOERR);
  auto series =
      tiegcm::TidiSeries::Load(path, 2, 2, 2002, tiegcm::ModelTime{80, 0, 0, 0},
                               tiegcm::ModelTime{81, 0, 0, 0});
  ASSERT_TRUE(series.has_value()) << series.error();
  auto field = series->At(2002, tiegcm::ModelTime{80, 6, 0, 0});
  ASSERT_TRUE(field.has_value()) << field.error();
  EXPECT_DOUBLE_EQ(field->un[static_cast<std::size_t>(1) * 6 + 3], 250.0);
  EXPECT_DOUBLE_EQ(field->vn[static_cast<std::size_t>(1) * 6 + 3], 400.0);
  EXPECT_DOUBLE_EQ(field->tn[3], 0.0);
  std::filesystem::remove(path);
}

// rd_ctmt / mk_ctmt in ctmt.F share the same monthly/hourly interpolation and unit conversion as GSWM.
// Day-of-year 15 is mid-January, and exact 00:00 skips hourly blending.
TEST(Ctmt, JanuaryCenterMatchesGswmInterpolator) {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / "tiegcm_ctmt_test.nc";
  int ncid = -1;
  ASSERT_EQ(nc_create(path.c_str(), NC_CLOBBER, &ncid), NC_NOERR);
  int time_dim = 0;
  int month_dim = 0;
  int lat_dim = 0;
  int lon_dim = 0;
  ASSERT_EQ(nc_def_dim(ncid, "time", 24, &time_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "nmonth", 12, &month_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "lat", 2, &lat_dim), NC_NOERR);
  ASSERT_EQ(nc_def_dim(ncid, "lon", 2, &lon_dim), NC_NOERR);
  const int dims[4] = {time_dim, month_dim, lat_dim, lon_dim};
  int z = 0;
  int tn = 0;
  int un = 0;
  int vn = 0;
  ASSERT_EQ(nc_def_var(ncid, "Z", NC_DOUBLE, 4, dims, &z), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "TN", NC_DOUBLE, 4, dims, &tn), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "UN", NC_DOUBLE, 4, dims, &un), NC_NOERR);
  ASSERT_EQ(nc_def_var(ncid, "VN", NC_DOUBLE, 4, dims, &vn), NC_NOERR);
  ASSERT_EQ(nc_enddef(ncid), NC_NOERR);
  const std::size_t n = 24 * 12 * 2 * 2;
  std::vector<double> height(n, 0.0);
  std::vector<double> temperature(n, 0.0);
  std::vector<double> zonal(n, 0.0);
  std::vector<double> meridional(n, 0.0);
  for (int hour = 0; hour < 24; ++hour) {
    for (int j = 0; j < 2; ++j) {
      for (int i = 0; i < 2; ++i) {
        const std::size_t index =
            ((static_cast<std::size_t>(hour) * 12 + 0) * 2 + j) * 2 + i;
        height[index] = 1.0;
        temperature[index] = 5.0;
        zonal[index] = 2.0;
        meridional[index] = 3.0;
      }
    }
  }
  ASSERT_EQ(nc_put_var_double(ncid, z, height.data()), NC_NOERR);
  ASSERT_EQ(nc_put_var_double(ncid, tn, temperature.data()), NC_NOERR);
  ASSERT_EQ(nc_put_var_double(ncid, un, zonal.data()), NC_NOERR);
  ASSERT_EQ(nc_put_var_double(ncid, vn, meridional.data()), NC_NOERR);
  ASSERT_EQ(nc_close(ncid), NC_NOERR);
  auto clim = tiegcm::LoadGswm(path, 2, 2);
  ASSERT_TRUE(clim.has_value()) << clim.error();
  auto field = tiegcm::GswmOnModelGrid(*clim, 15, 0, 0, 0);
  ASSERT_TRUE(field.has_value()) << field.error();
  auto boundary = tiegcm::AssembleLowerBoundary(field->nlonp4, field->nlat, {});
  ASSERT_TRUE(boundary.has_value());
  ASSERT_TRUE(tiegcm::AddLowerBoundary(*field, &*boundary).has_value());
  EXPECT_DOUBLE_EQ(field->tn[2], 5.0);
  EXPECT_DOUBLE_EQ(field->z[2], 100.0);
  EXPECT_DOUBLE_EQ(field->un[2], 200.0);
  EXPECT_DOUBLE_EQ(field->vn[2], 300.0);
  EXPECT_DOUBLE_EQ(boundary->tn[2], tiegcm::kLowerBoundaryTemperature + 5.0);
  EXPECT_DOUBLE_EQ(boundary->z[2], tiegcm::LowerBoundaryGeopotential() + 100.0);
  std::filesystem::remove(path);
}

}  // namespace

// Bitwise golden comparison against original Fortran tiegcm/src/sphpac.F
// (gfortran -O2 -fdefault-real-8): alfk over full (n,m) grid (n=1..20, m=1..3,
// covering both bndry call sites, including cp(11) at n=20, ma=2) + lfpt across theta.
TEST(HoughAlfk, MatchesFortranBind) {
  struct AlfkGolden {
    int n;
    int m;
    std::array<std::uint64_t, 11> cp_bits;
  };
  static constexpr AlfkGolden kGolden[] = {
      {1, 1, {0x3febb67ae8584caaULL}},
      {1, 2, {0x0000000000000000ULL}},
      {1, 3, {0x0000000000000000ULL}},
      {2, 1, {0x3feefbdeb14f4edaULL, 0x0000000000000000ULL}},
      {2, 2, {0x3feefbdeb14f4edbULL, 0xbfdefbdeb14f4edaULL}},
      {2, 3, {0x0000000000000000ULL, 0x0000000000000000ULL}},
      {3, 1, {0x3fc9ec474a261263ULL, 0x3ff033ac8e57cb7eULL}},
      {3, 2, {0x3fe47e7054af0989ULL, 0xbfe47e7054af0989ULL}},
      {3, 3, {0x3fe9198c8b8307c9ULL, 0xbfd0bbb307acafdbULL}},
      {4,
       1,
       {0x3fd2f9422c23c47eULL, 0x3ff09a19e69f4beeULL, 0x0000000000000000ULL}},
      {4,
       2,
       {0x3fe41fe68f0af33dULL, 0x3fdad5336963eefbULL, 0xbfe77a8cfc37711cULL}},
      {4,
       3,
       {0x3fe9198c8b8307c8ULL, 0xbfd9198c8b8307c8ULL, 0x0000000000000000ULL}},
      {5,
       1,
       {0x3fb9b0c25315c2ceULL, 0x3fd67aaa08b30a75ULL, 0x3ff0dbff868647d8ULL}},
      {5,
       2,
       {0x3fe0fe1e036d703cULL, 0x3fd0fe1e036d703cULL, 0xbfe97d2d0524285aULL}},
      {5,
       3,
       {0x3fd4cfc8a5c43b10ULL, 0x3fe68bc408e9eaa7ULL, 0xbfdf37acf8a65898ULL}},
      {6,
       1,
       {0x3fc4a74489a6c65cULL, 0x3fd8c8b8a52e87a3ULL, 0x3ff109fef18ffd40ULL,
        0x0000000000000000ULL}},
      {6,
       2,
       {0x3fe053f3c049cc48ULL, 0x3fdbc1eb2d4a41adULL, 0x3fc397f14d255b89ULL,
        0xbfeaf0ebca135dddULL}},
      {6,
       3,
       {0x3fdd63e9f3b8094eULL, 0x3fe397f14d255b8aULL, 0xbfe1f5f286b793e9ULL,
        0x0000000000000000ULL}},
      {7,
       1,
       {0x3fb002c7c228bf6fULL, 0x3fc9f0062b2d8810ULL, 0x3fda6afccd29a24aULL,
        0x3ff12bf11ef4a97dULL}},
      {7,
       2,
       {0x3fdd69f0b37d8d1fULL, 0x3fd65ac12c40b2eeULL, 0x3fb141909fea1559ULL,
        0xbfec0a8b03dc62b1ULL}},
      {7,
       3,
       {0x3fc8f55dbd09d6d1ULL, 0x3fe0391687accb9fULL, 0x3fe0c712ec96422bULL,
        0xbfe3d3ff179a4e33ULL}},
      {8,
       1,
       {0x3fbb0ed14478a0ddULL, 0x3fcdc37fcb517dc2ULL, 0x3fdba33fcf14d035ULL,
        0x3ff14607e16d0221ULL, 0x0000000000000000ULL}},
      {8,
       2,
       {0x3fdc4c3d350894f9ULL, 0x3fd9df4de7584db0ULL, 0x3fd1c9858f0cb569ULL,
        0x0000000000000000ULL, 0xbfece7790874a6cbULL}},
      {8,
       3,
       {0x3fd3b47f7c75d4b9ULL, 0x3fe06bbf92623145ULL, 0x3fdc767f41ff889aULL,
        0xbfe558df717fa673ULL, 0x0000000000000000ULL}},
      {9,
       1,
       {0x3fa6631d7589e5ccULL, 0x3fc19704dc5a1003ULL, 0x3fd0555ff12f0ee0ULL,
        0x3fdc9567e6125a08ULL, 0x3ff15ab5f041ffceULL}},
      {9,
       2,
       {0x3fda4053ff799b49ULL, 0x3fd68047ff8cce3eULL, 0x3fcbdbc6dadf17baULL,
        0xbfabdbc6dadf17b9ULL, 0xbfed9983488d0935ULL}},
      {9,
       3,
       {0x3fc12f7ccad7fcafULL, 0x3fd7bb7b9205b246ULL, 0x3fdfea7a0afed544ULL,
        0x3fd7efdb883f1ff4ULL, 0xbfe69b6bc7c9d711ULL}},
      {10,
       1,
       {0x3fb383d677efaee2ULL, 0x3fc4b5b4942d60caULL, 0x3fd179505d0649abULL,
        0x3fdd56bfd1eaf3caULL, 0x3ff16b81e4a380c0ULL, 0x0000000000000000ULL}},
      {10,
       2,
       {0x3fd959c89bf78e57ULL, 0x3fd7f13d76db94a9ULL, 0x3fd36e07781eae1eULL,
        0x3fc54c4d1c4903c9ULL, 0xbfb9687febd959d8ULL, 0xbfee2c17e8121ab1ULL}},
      {10,
       3,
       {0x3fccb9ac909e6f60ULL, 0x3fd9cb4c96c2835aULL, 0x3fde56615a0a9793ULL,
        0x3fd3ee8ca30aab51ULL, 0xbfe7ab47019cab70ULL, 0x0000000000000000ULL}},
      {11,
       1,
       {0x3fa0c781ecfcf06aULL, 0x3fb9f7cf2bb83737ULL, 0x3fc72f8b4276c39aULL,
        0x3fd264dd69a27c76ULL, 0x3fddf4b90b1e902eULL, 0x3ff1796bf1272970ULL}},
      {11,
       2,
       {0x3fd7ea0a46e41dd3ULL, 0x3fd5a2fd1b917051ULL, 0x3fd0acc4fd2f9ae4ULL,
        0x3fbf57e5fedf848cULL, 0xbfc183f177d7428bULL, 0xbfeea6e691b8b473ULL}},
      {11,
       3,
       {0x3fb990bc781f487aULL, 0x3fd228d72490202fULL, 0x3fdaa16efd20962bULL,
        0x3fdc74ea2a47647dULL, 0x3fd0625846e3495fULL, 0xbfe893846a54ee0fULL}},
      {12,
       1,
       {0x3fade2834a2ae260ULL, 0x3fbf2148c297567cULL, 0x3fc9335348315e66ULL,
        0x3fd32701dab4e158ULL, 0x3fde783d21c2ac52ULL, 0x3ff18523269cbcafULL,
        0x0000000000000000ULL}},
      {12,
       2,
       {0x3fd72dc5e217f3e9ULL, 0x3fd6469646ffbf30ULL, 0x3fd370eb83bae0ceULL,
        0x3fcc6e139758daa3ULL, 0x3fb59b5691be68baULL, 0xbfc59b5691be68b8ULL,
        0xbfef0f4c7181b689ULL}},
      {12,
       3,
       {0x3fc61ee05abad909ULL, 0x3fd4959eff1889f8ULL, 0x3fdab1e73e15a25eULL,
        0x3fda767a61297b1dULL, 0x3fca767a61297b1dULL, 0xbfe95c3547c7c0a7ULL,
        0x0000000000000000ULL}},
      {13,
       1,
       {0x3f9a5b765daabbc7ULL, 0x3fb4379c3f1e98bfULL, 0x3fc1adff27650727ULL,
        0x3fcadf83d57ad7abULL, 0x3fd3c9d31d32e4a0ULL, 0x3fdee77135807803ULL,
        0x3ff18f233b7d5b76ULL}},
      {13,
       2,
       {0x3fd619eb508d4277ULL, 0x3fd49826e8268992ULL, 0x3fd164fdf12cce63ULL,
        0x3fc80939aa59d75eULL, 0x3faa389bffa7d3adULL, 0xbfc920ead500d585ULL,
        0xbfef69258a410ae6ULL}},
      {13,
       3,
       {0x3fb3fdc7cd2ec2efULL, 0x3fccd9e3424c366bULL, 0x3fd60d2384db88fbULL,
        0x3fda4557fafe5906ULL, 0x3fd87586e0db26bfULL, 0x3fc4d5e4ac94c231ULL,
        0xbfea0b5dd7b9f2bcULL}},
      {14,
       1,
       {0x3fa7d72984d81cb0ULL, 0x3fb8901b430d34e8ULL, 0x3fc3721595151f3dULL,
        0x3fcc48d993077346ULL, 0x3fd4545c61ad5addULL, 0x3fdf46b582948bcbULL,
        0x3ff197c619738ea2ULL, 0x0000000000000000ULL}},
      {14,
       2,
       {0x3fd57d50e88f55f0ULL, 0x3fd4de9fce28bd4dULL, 0x3fd2f284f33d55c3ULL,
        0x3fcf02dd6f6df9abULL, 0x3fc41a24483b2561ULL, 0x3f968db8510a29ecULL,
        0xbfcc3126654cb46eULL, 0xbfefb74b31f64afcULL}},
      {14,
       3,
       {0x3fc1b52510c8bc17ULL, 0x3fd0d032b56e6f5bULL, 0x3fd6d851011c41abULL,
        0x3fd98a29b4b0fefaULL, 0x3fd6807019853b7cULL, 0x3fbf94d33a46388bULL,
        0xbfeaa592392b3fb5ULL, 0x0000000000000000ULL}},
      {15,
       1,
       {0x3f9568f40bb50449ULL, 0x3fb054fbcdda7e6eULL, 0x3fbc35b2ef339497ULL,
        0x3fc4f1907b493426ULL, 0x3fcd7df53fe47877ULL, 0x3fd4cbb036e6062eULL,
        0x3fdf993d9fe28115ULL, 0x3ff19f4eacdbdbaeULL}},
      {15,
       2,
       {0x3fd4a4c077fbb2faULL, 0x3fd395bd29a005b1ULL, 0x3fd15f13573d6cd4ULL,
        0x3fcb8a1198981716ULL, 0x3fc09163b2565917ULL, 0xbf6f5f0883ab12f7ULL,
        0xbfcee18c619c6672ULL, 0xbfeffbe3ae3d6a1aULL}},
      {15,
       3,
       {0x3fb031b34e8553b9ULL, 0x3fc7996249f26decULL, 0x3fd277ef3fbd5904ULL,
        0x3fd729bd596e7ec6ULL, 0x3fd89e85932dbd72ULL, 0x3fd49ec30b83dfa6ULL,
        0x3fb67ea63b1b7f9eULL, 0xbfeb2e5e32168f89ULL}},
      {16,
       1,
       {0x3fa398d5bce2abd0ULL, 0x3fb40c9ba7a4f2b5ULL, 0x3fbf510c84ccc0eaULL,
        0x3fc63b1d6e12ee14ULL, 0x3fce897731ecfde2ULL, 0x3fd5338e00491c84ULL,
        0x3fdfe16f20aa9e8dULL, 0x3ff1a5efcd83057cULL, 0x0000000000000000ULL}},
      {16,
       2,
       {0x3fd4203026d534cfULL, 0x3fd3adb1ed14bc2bULL, 0x3fd24d689dd83547ULL,
        0x3fcfc3b3734475dcULL, 0x3fc85a4dd85f2729ULL, 0x3fbac2e23419cb64ULL,
        0xbf9b869f860be71aULL, 0xbfd0a155b651dba4ULL, 0xbff01c4b089f4cc7ULL}},
      {16,
       3,
       {0x3fbd2d4d404a9fe5ULL, 0x3fcc0e055b5b7262ULL, 0x3fd392cb8b5a9602ULL,
        0x3fd724ded8250fa1ULL, 0x3fd79649051e6b7fULL, 0x3fd2d4207765c038ULL,
        0x3fac8cf3525403aeULL, 0xbfeba88bb7c16391ULL, 0x0000000000000000ULL}},
      {17,
       1,
       {0x3f91d6b192589698ULL, 0x3fab1d5fd434bb78ULL, 0x3fb73a483ebc63a5ULL,
        0x3fc0ff98f166f51dULL, 0x3fc759781084fc47ULL, 0x3fcf7348e73af5bfULL,
        0x3fd58eca2ced4d37ULL, 0x3fe0108f4666fd3bULL, 0x3ff1abd0cd7149c1ULL}},
      {17,
       2,
       {0x3fd37070639cda36ULL, 0x3fd2a961a74ee5f7ULL, 0x3fd10d58a26d175bULL,
        0x3fccf820c27c3d7fULL, 0x3fc56d4d3f90e953ULL, 0x3fb4fd5b5864287fULL,
        0xbfa859180a5fb400ULL, 0xbfd1b0bb778988d1ULL, 0xbff0375682e8bd6bULL}},
      {17,
       3,
       {0x3faaef8e61b9ea94ULL, 0x3fc3c0bdbf21f044ULL, 0x3fcf619065ae5991ULL,
        0x3fd44372cd4b46d6ULL, 0x3fd6e2d6fe5eb597ULL, 0x3fd67ea93d3b9ffcULL,
        0x3fd121e3acd36c66ULL, 0x3f9b3c708256ac53ULL, 0xbfec1654066961b6ULL}},
      {18,
       1,
       {0x3fa07b4bbfaa1b9bULL, 0x3fb0c802a738d63bULL, 0x3fb9fa8df41a7300ULL,
        0x3fc22abcc7585069ULL, 0x3fc854aa8afad966ULL, 0x3fd020b74341570dULL,
        0x3fd5df92266a37aaULL, 0x3fe02cdbf161e8a0ULL, 0x3ff1b1109003166fULL,
        0x0000000000000000ULL}},
      {18,
       2,
       {0x3fd2fe7f8ddc356bULL, 0x3fd2a8b080d0cb11ULL, 0x3fd1a210038ed323ULL,
        0x3fcfb33b47d358a4ULL, 0x3fca5aeddaa55e2eULL, 0x3fc2bcb71d7f2356ULL,
        0x3faf7ccc4ab47b3fULL, 0xbfb0f246d66d941fULL, 0xbfd2a41ab8abbc87ULL,
        0xbff04f97619644f6ULL}},
      {18,
       3,
       {0x3fb8939ac7e0a91eULL, 0x3fc7d4f32e6d3f16ULL, 0x3fd0e8d6cd5a06e6ULL,
        0x3fd4a3c5404ea3abULL, 0x3fd675a37ffa24f3ULL, 0x3fd5607a029a9738ULL,
        0x3fcf10314bc8a3beULL, 0x0000000000000000ULL, 0xbfec79828577eb6eULL,
        0x0000000000000000ULL}},
      {19,
       1,
       {0x3f8e527475a332f7ULL, 0x3fa6fc1b5be8e243ULL, 0x3fb39463285e1607ULL,
        0x3fbc627a8ace13caULL, 0x3fc331f91a6c7cfcULL, 0x3fc932da80730717ULL,
        0x3fd07c484c8dbf3aULL, 0x3fd62799ec17afe5ULL, 0x3fe0462d1d9f9f3aULL,
        0x3ff1b5c7af4bd2ecULL}},
      {19,
       2,
       {0x3fd26c3afb002a80ULL, 0x3fd1d4e851683416ULL, 0x3fd09ddad85a80aeULL,
        0x3fcd6856d34f9bfbULL, 0x3fc7ea1b2c95210bULL, 0x3fc042886de79d1eULL,
        0x3fa5ea5ed6ea4310ULL, 0xbfb5455c0cd4502cULL, 0xbfd37f946117f427ULL,
        0xbff06576f48e5321ULL}},
      {19,
       3,
       {0x3fa6dce427a484c3ULL, 0x3fc0d76bd4a556d8ULL, 0x3fcb06cac6f8b4f9ULL,
        0x3fd1c746c43b809eULL, 0x3fd4c730907c3fd5ULL, 0x3fd5ea435db587ebULL,
        0x3fd441a215712f8aULL, 0x3fcc0c1b80269097ULL, 0xbf98ee5155779cf7ULL,
        0xbfecd38e0ad24d7eULL}},
      {20,
       1,
       {0x3f9c3a68780ac24dULL, 0x3faca4adc519f9c3ULL, 0x3fb60885ab4f0edeULL,
        0x3fbe81f428461492ULL, 0x3fc41b7831d11930ULL, 0x3fc9f8d095ae15ddULL,
        0x3fd0ce2c9d164a62ULL, 0x3fd6683b7c1db883ULL, 0x3fe05cf58b7ac1b1ULL,
        0x3ff1ba0a01c4fc80ULL, 0x0000000000000000ULL}},
      {20,
       2,
       {0x3fd20902191fcaa8ULL, 0x3fd1c6bc3ff5b079ULL, 0x3fd0fcab0bb41054ULL,
        0x3fcf40b8c34fbfd7ULL, 0x3fcb3b737f67c818ULL, 0x3fc5a2f6110fd394ULL,
        0x3fbbf27dd609c69eULL, 0x3f9a4da39c456f95ULL, 0xbfb93512206d35b0ULL,
        0xbfd44683732030bdULL, 0xbff0794acd8a2799ULL}},
      {20,
       3,
       {0x3fb511cfc77dcfbbULL, 0x3fc48d9c4158d872ULL, 0x3fcd806bc80b495bULL,
        0x3fd25eec523fce9dULL, 0x3fd4bc63a7f3b5dcULL, 0x3fd54a2c55bcae69ULL,
        0x3fd3260da509e34eULL, 0x3fc93556036482bbULL, 0xbfa7ea654b6c7c07ULL,
        0xbfed25ab73ec3728ULL, 0x0000000000000000ULL}},
  };
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  for (const auto& g : kGolden) {
    const int ncp = g.n / 2 + 1;
    const std::vector<double> ours = tiegcm::HoughAlfk(g.n, g.m);
    ASSERT_EQ(static_cast<int>(ours.size()), ncp) << g.n << "," << g.m;
    for (int k = 0; k < ncp; ++k) {
      EXPECT_EQ(bits(ours[static_cast<std::size_t>(k)]),
                g.cp_bits[static_cast<std::size_t>(k)])
          << "n=" << g.n << " m=" << g.m << " k=" << k;
      if (HasFailure()) break;
    }
    if (HasFailure()) break;
  }
}

TEST(HoughLfpt, MatchesFortranBind) {
  struct LfptGolden {
    int n;
    int m;
    std::array<std::uint64_t, 9> pb_bits;
  };
  static constexpr LfptGolden kGolden[] = {
      {1,
       1,
       {0x0000000000000000ULL, 0x3fd535e1477bbbdcULL, 0x3fe3988e1409212fULL,
        0x3fe99a71e940be42ULL, 0x3febb67ae8584caaULL, 0x3fe99a71e940be43ULL,
        0x3fe3988e1409212fULL, 0x3fd535e1477bbbdfULL, 0x3c9e91a9fbe538a5ULL}},
      {1,
       2,
       {0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL}},
      {1,
       3,
       {0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL}},
      {2,
       1,
       {0x0000000000000000ULL, 0x3fe5e8add236a58fULL, 0x3feefbdeb14f4edaULL,
        0x3fe5e8add236a590ULL, 0x3ca116adddf7814cULL, 0xbfe5e8add236a58fULL,
        0xbfeefbdeb14f4edaULL, 0xbfe5e8add236a591ULL, 0xbcb116adddf7814cULL}},
      {2,
       2,
       {0x3c90000000000000ULL, 0x3fc22661be315296ULL, 0x3fdefbdeb14f4edaULL,
        0x3fea724641c2fa35ULL, 0x3feefbdeb14f4edaULL, 0x3fea724641c2fa36ULL,
        0x3fdefbdeb14f4eddULL, 0x3fc22661be31529aULL, 0x3c90000000000000ULL}},
      {2,
       3,
       {0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL,
        0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000000ULL}},
      {3,
       1,
       {0x0000000000000000ULL, 0x3ff035667fce41d0ULL, 0x3feb7ed6159fadc6ULL,
        0xbfc9a6d8e6ac3e3bULL, 0xbfe9ec474a261263ULL, 0xbfc9a6d8e6ac3e4bULL,
        0x3feb7ed6159fadc5ULL, 0x3ff035667fce41d2ULL, 0x3cbc983d06552e51ULL}},
      {3,
       2,
       {0x0000000000000000ULL, 0x3fd62eb45564009eULL, 0x3fecfb95bb9dcc0cULL,
        0x3feac6cd78b92bfdULL, 0x3ca69b281520753fULL, 0xbfeac6cd78b92bfcULL,
        0xbfecfb95bb9dcc0cULL, 0xbfd62eb4556400a2ULL, 0x0000000000000000ULL}},
      {3,
       3,
       {0x0000000000000000ULL, 0x3fae023dc218c3b0ULL, 0x3fd7aa10d193c22eULL,
        0x3fea6415664da5b4ULL, 0x3ff0bbb307acafdbULL, 0x3fea6415664da5b7ULL,
        0x3fd7aa10d193c22eULL, 0x3fae023dc218c3bcULL, 0x3950000000000000ULL}},
      {4,
       1,
       {0x0000000000000000ULL, 0x3ff3f4c053cbc9cdULL, 0x3fd2f9422c23c480ULL,
        0xbfea7ee6f2e59c1dULL, 0xbcaf64cc7effa67cULL, 0x3fea7ee6f2e59c1fULL,
        0xbfd2f9422c23c477ULL, 0xbff3f4c053cbc9ceULL, 0xbcc4eddda9ffc452ULL}},
      {4,
       2,
       {0x0000000000000000ULL, 0x3fe38c945d975bddULL, 0x3ff0c54021de755dULL,
        0x3f926a462e72ec2fULL, 0xbfead5336963eefbULL, 0x3f926a462e72eb9aULL,
        0x3ff0c54021de755dULL, 0x3fe38c945d975bdfULL, 0x0000000000000000ULL}},
      {4,
       3,
       {0x0000000000000000ULL, 0x3fc4cb195db536f4ULL, 0x3fe9198c8b8307c8ULL,
        0x3fee4c52e2f05586ULL, 0x3cabafca5331d357ULL, 0xbfee4c52e2f05586ULL,
        0xbfe9198c8b8307c9ULL, 0xbfc4cb195db536fcULL, 0x0000000000000000ULL}},
      {5,
       1,
       {0x0000000000000000ULL, 0x3ff561eae21b86a8ULL, 0xbfdb3fb4d7ab24dcULL,
        0xbfdc79d3477771a8ULL, 0x3fe9b0c25315c2cfULL, 0xbfdc79d3477771a0ULL,
        0xbfdb3fb4d7ab24e0ULL, 0x3ff561eae21b86a8ULL, 0x3ccc5695ae36c233ULL}},
      {5,
       2,
       {0x0000000000000000ULL, 0x3fecb46b7cec0b26ULL, 0x3fe807feab1c4274ULL,
        0xbfe8e54032480a1aULL, 0xbcb2be74eccebdddULL, 0x3fe8e54032480a1eULL,
        0xbfe807feab1c4271ULL, 0xbfecb46b7cec0b2bULL, 0x0000000000000000ULL}},
      {5,
       3,
       {0x0000000000000000ULL, 0x3fd4c8576d1abd69ULL, 0x3ff12b32876d69e2ULL,
        0x3fcbd5fced5a8666ULL, 0xbfebbfb6325af96bULL, 0x3fcbd5fced5a8655ULL,
        0x3ff12b32876d69e2ULL, 0x3fd4c8576d1abd70ULL, 0x3970000000000000ULL}},
      {6,
       1,
       {0x0000000000000000ULL, 0x3ff411e8f830682eULL, 0xbfecea2cc0b648e8ULL,
        0x3fdeb6329664916aULL, 0x3cb6c83188878e50ULL, 0xbfdeb63296649174ULL,
        0x3fecea2cc0b648eaULL, 0xbff411e8f830682aULL, 0xbcd239c13a060b73ULL}},
      {6,
       2,
       {0xbca0000000000000ULL, 0x3ff283942447b875ULL, 0x3fba1fec66dc7a19ULL,
        0xbfe4b3348845a4a3ULL, 0x3fea1fec66dc7a0dULL, 0xbfe4b3348845a4a2ULL,
        0x3fba1fec66dc79e9ULL, 0x3ff283942447b876ULL, 0xbca0000000000000ULL}},
      {6,
       3,
       {0x0000000000000000ULL, 0x3fe148cede6483a2ULL, 0x3ff053f3c049cc48ULL,
        0xbfe5e713bbe63370ULL, 0xbcb59ce790e26bd7ULL, 0x3fe5e713bbe63375ULL,
        0xbff053f3c049cc47ULL, 0xbfe148cede6483a6ULL, 0xb970000000000000ULL}},
      {7,
       1,
       {0x0000000000000000ULL, 0x3ff00d2824da6d02ULL, 0xbfeb9fcab6d2667bULL,
        0x3fea0ab0bf6a9649ULL, 0xbfe99e0c69dacbebULL, 0x3fea0ab0bf6a964aULL,
        0xbfeb9fcab6d26679ULL, 0x3ff00d2824da6cfeULL, 0x3cd69b281520753eULL}},
      {7,
       2,
       {0x0000000000000000ULL, 0x3ff5791631488cc7ULL, 0xbfe2db856701bebbULL,
        0x3fd00cfdb0ab3240ULL, 0x3cb9f4cdadfeb621ULL, 0xbfd00cfdb0ab3251ULL,
        0x3fe2db856701bebeULL, 0xbff5791631488cc8ULL, 0x0000000000000000ULL}},
      {7,
       3,
       {0x0000000000000000ULL, 0x3fe949dc3c261d70ULL, 0x3fe20a5d04462d99ULL,
        0xbfe92ed465d6dc51ULL, 0x3fea9f52ebc63a73ULL, 0xbfe92ed465d6dc50ULL,
        0x3fe20a5d04462d96ULL, 0x3fe949dc3c261d78ULL, 0x0000000000000000ULL}},
      {8,
       1,
       {0x0000000000000000ULL, 0x3fe39a9a65798d49ULL, 0xbfd4df8b7df6a802ULL,
        0x3fc2e369ff433999ULL, 0xbcbdd8b8ad793a43ULL, 0xbfc2e369ff43397eULL,
        0x3fd4df8b7df6a7f1ULL, 0xbfe39a9a65798d3bULL, 0xbcdb49cd6b6785b9ULL}},
      {8,
       2,
       {0xbca0000000000000ULL, 0x3ff6901cb45b950cULL, 0xbfeeb92c82b8dc41ULL,
        0x3fead4d742b66dfcULL, 0xbfe9df4de7584db0ULL, 0x3fead4d742b66e01ULL,
        0xbfeeb92c82b8dc42ULL, 0x3ff6901cb45b950aULL, 0xbca0000000000000ULL}},
      {8,
       3,
       {0x0000000000000000ULL, 0x3ff0b9b4ebffeea3ULL, 0xbfc183ff8b1367baULL,
        0x3f937d56676f575bULL, 0x3cbcfb3438aa373eULL, 0xbf937d56676f5835ULL,
        0x3fc183ff8b1367daULL, 0xbff0b9b4ebffeea5ULL, 0x0000000000000000ULL}},
      {9,
       1,
       {0x0000000000000000ULL, 0x3fc15201b4bf1d88ULL, 0x3fd985a39c9d326eULL,
        0xbfe660ceff7145c8ULL, 0x3fe995d886547464ULL, 0xbfe660ceff7145cfULL,
        0x3fd985a39c9d3278ULL, 0x3fc15201b4bf1d40ULL, 0x3ce020834f46c451ULL}},
      {9,
       2,
       {0x3ca0000000000000ULL, 0x3ff55c63fb876fc3ULL, 0xbfe9c29908b4d98eULL,
        0x3fda1d21e6648ed4ULL, 0xbcc08bf8c200f975ULL, 0xbfda1d21e6648ec7ULL,
        0x3fe9c29908b4d98aULL, 0xbff55c63fb876fc0ULL, 0xbca0000000000000ULL}},
      {9,
       3,
       {0x0000000000000000ULL, 0x3ff44a78ae9a1e60ULL, 0xbfe84dd099dd231cULL,
        0x3fe943e239685bf0ULL, 0xbfea2ffb1cb6d660ULL, 0x3fe943e239685bf6ULL,
        0xbfe84dd099dd231eULL, 0x3ff44a78ae9a1e63ULL, 0xb990000000000000ULL}},
      {10,
       1,
       {0x0000000000000000ULL, 0xbfd71c47db322a21ULL, 0x3fec8ad669c1d286ULL,
        0xbfe5e8fe37afc57bULL, 0x3cc2737b191b82e8ULL, 0x3fe5e8fe37afc57aULL,
        0xbfec8ad669c1d289ULL, 0x3fd71c47db322a44ULL, 0xbce2be74eccebddfULL}},
      {10,
       2,
       {0x0000000000000000ULL, 0x3ff1c63872ebe4dcULL, 0xbfca36864a327adbULL,
        0xbfe0856c9ce5ac11ULL, 0x3fe9c0cbcb241ed4ULL, 0xbfe0856c9ce5ac1aULL,
        0xbfca36864a327ab1ULL, 0x3ff1c63872ebe4d5ULL, 0x0000000000000000ULL}},
      {10,
       3,
       {0x0000000000000000ULL, 0x3ff6b7ff3af821e8ULL, 0xbfefa80c8a7a5b62ULL,
        0x3fe3a4b1df2dc077ULL, 0xbcc21b2f0741b519ULL, 0xbfe3a4b1df2dc073ULL,
        0x3fefa80c8a7a5b61ULL, 0xbff6b7ff3af821e7ULL, 0x0000000000000000ULL}},
      {11,
       1,
       {0x0000000000000000ULL, 0xbfe9bec1d8ac3c5dULL, 0x3febbd0034c76f4dULL,
        0x3fc62ad365e46878ULL, 0xbfe991890799cffeULL, 0x3fc62ad365e468a8ULL,
        0x3febbd0034c76f4aULL, 0xbfe9bec1d8ac3c6dULL, 0x3ce57d0fab73ee2eULL}},
      {11,
       2,
       {0x0000000000000000ULL, 0x3fe826f47aeb6173ULL, 0x3fe0420f9e8a656aULL,
        0xbfe9dbcc45ca3377ULL, 0x3cc41924b56fc755ULL, 0x3fe9dbcc45ca3378ULL,
        0xbfe0420f9e8a6570ULL, 0xbfe826f47aeb6160ULL, 0x0000000000000000ULL}},
      {11,
       3,
       {0x0000000000000000ULL, 0x3ff776e0e9aad1f0ULL, 0xbfe661b0e5fcf02cULL,
        0xbfd2e45218f14e3fULL, 0x3fe9f89ef3ef048dULL, 0xbfd2e45218f14e56ULL,
        0xbfe661b0e5fcf026ULL, 0x3ff776e0e9aad1efULL, 0xb990000000000000ULL}},
      {12,
       1,
       {0x0000000000000000ULL, 0xbff212ae736a37edULL, 0x3fd59ae3e6ef5971ULL,
        0x3fea26dd82f8ad40ULL, 0xbcc5fa009c349a17ULL, 0xbfea26dd82f8ad47ULL,
        0xbfd59ae3e6ef5958ULL, 0x3ff212ae736a37f2ULL, 0xbce85ae089a5cae8ULL}},
      {12,
       2,
       {0x3cb8000000000000ULL, 0x3fd386d31b03946aULL, 0x3fedd5b2fa621033ULL,
        0xbfbc9ae2072b5364ULL, 0xbfe9aff4c9ccf823ULL, 0xbfbc9ae2072b5315ULL,
        0x3fedd5b2fa621036ULL, 0x3fd386d31b03943eULL, 0x3cb8000000000000ULL}},
      {12,
       3,
       {0x0000000000000000ULL, 0x3ff62954dfbd6cc8ULL, 0xbfa339cf011bc28eULL,
        0xbfeafb5fcf2d31baULL, 0x3cc5b074eab11ddeULL, 0x3feafb5fcf2d31c0ULL,
        0x3fa339cf011bc1beULL, 0xbff62954dfbd6cc2ULL, 0x3990000000000000ULL}},
      {13,
       1,
       {0x0000000000000000ULL, 0xbff499f46eb5ff1cULL, 0xbfd8d52ff1af2a08ULL,
        0x3fdd0a9834e1bf87ULL, 0x3fe98efe6a57fbe0ULL, 0x3fdd0a9834e1bf74ULL,
        0xbfd8d52ff1af2a18ULL, 0xbff499f46eb5ff1cULL, 0x3ceb56a1d709112eULL}},
      {13,
       2,
       {0x3ca0000000000000ULL, 0xbfc770e74fcc895aULL, 0x3fea7190299deb0aULL,
        0x3fe70a330c4e51adULL, 0xbcc7a3ec5092d662ULL, 0xbfe70a330c4e51b6ULL,
        0xbfea7190299deb06ULL, 0x3fc770e74fcc89beULL, 0xbca0000000000000ULL}},
      {13,
       3,
       {0x0000000000000000ULL, 0x3ff2b38859af2210ULL, 0x3fe4879c760b33e2ULL,
        0xbfd79d59c4791e31ULL, 0xbfe9d8eda4702d2bULL, 0xbfd79d59c4791e1dULL,
        0x3fe4879c760b33e8ULL, 0x3ff2b38859af220aULL, 0x3990000000000000ULL}},
      {14,
       1,
       {0x0000000000000000ULL, 0xbff412766b6f958cULL, 0xbfec6470cf0835d8ULL,
        0xbfde047c4a1bd902ULL, 0x3cc9802bf74c4491ULL, 0x3fde047c4a1bd91cULL,
        0x3fec6470cf0835ddULL, 0x3ff412766b6f9587ULL, 0xbcee6f32ae9a4716ULL}},
      {14,
       2,
       {0xbcb0000000000000ULL, 0xbfe4ae7ff76a5f11ULL, 0x3fcfe391af9c8447ULL,
        0x3fe5601647947760ULL, 0x3fe9a5ac58fc3936ULL, 0x3fe560164794775dULL,
        0x3fcfe391af9c840dULL, 0xbfe4ae7ff76a5f26ULL, 0xbcb0000000000000ULL}},
      {14,
       3,
       {0x0000000000000000ULL, 0x3fea8d7fcf13c002ULL, 0x3feee6eb0991eba3ULL,
        0x3fe1a281e836dec2ULL, 0xbcc941189c9f84dbULL, 0xbfe1a281e836deceULL,
        0xbfeee6eb0991eba4ULL, 0xbfea8d7fcf13bfeeULL, 0x3990000000000000ULL}},
      {15,
       1,
       {0x0000000000000000ULL, 0xbff08de03dc10a08ULL, 0xbfebce8421823cceULL,
        0xbfea0604fca27b5cULL, 0xbfe98d5eef89ddedULL, 0xbfea0604fca27b5eULL,
        0xbfebce8421823ccaULL, 0xbff08de03dc10a00ULL, 0x3cf0d1c8434f8bd9ULL}},
      {15,
       2,
       {0x3cc0000000000000ULL, 0xbff057a2d65d64e7ULL, 0xbfde14d065b509bcULL,
        0xbfca0cf9753b4ff8ULL, 0x3ccb2d412509e2f3ULL, 0x3fca0cf9753b5037ULL,
        0x3fde14d065b509cdULL, 0x3ff057a2d65d64f0ULL, 0xbcc0000000000000ULL}},
      {15,
       3,
       {0x0000000000000000ULL, 0x3fd98373c74df6feULL, 0x3fe81c43b0efad38ULL,
        0x3fe98a22d99736cfULL, 0x3fe9c50b07ca6a7eULL, 0x3fe98a22d99736ceULL,
        0x3fe81c43b0efad32ULL, 0x3fd98373c74df6caULL, 0x0000000000000000ULL}},
      {16,
       1,
       {0x0000000000000000ULL, 0xbfe5215239c03639ULL, 0xbfd5fddbf14afa65ULL,
        0xbfc3c3ac8d815980ULL, 0xbccd061dd2ee6ed4ULL, 0x3fc3c3ac8d81594aULL,
        0x3fd5fddbf14afa45ULL, 0x3fe5215239c0361eULL, 0xbcf279691ccc7066ULL}},
      {16,
       2,
       {0x3cb0000000000000ULL, 0xbff4171ff66d0096ULL, 0xbfed6475e42d3dfaULL,
        0xbfea5ffb0e682b1bULL, 0xbfe99eee7d6b8e4cULL, 0xbfea5ffb0e682b24ULL,
        0xbfed6475e42d3dfeULL, 0xbff4171ff66d0099ULL, 0x3cb0000000000000ULL}},
      {16,
       3,
       {0x0000000000000000ULL, 0xbfb405281e4ea164ULL, 0x3fbef4c97e2ff426ULL,
        0x3fb263c62f7196bbULL, 0x3ccccedf8c1c06c2ULL, 0xbfb263c62f71964dULL,
        0xbfbef4c97e2ff39dULL, 0x3fb405281e4ea245ULL, 0x39a0000000000000ULL}},
      {17,
       1,
       {0x0000000000000000ULL, 0xbfc7f733c1ccc338ULL, 0x3fd87674eb4d2ca0ULL,
        0x3fe63b837c97d11aULL, 0x3fe98c45901206afULL, 0x3fe63b837c97d129ULL,
        0x3fd87674eb4d2cb4ULL, 0xbfc7f733c1ccc2bcULL, 0x3cf42e12101bba0aULL}},
      {17,
       2,
       {0x3cd4000000000000ULL, 0xbff5097d5454e770ULL, 0xbfeacfd60d0239f7ULL,
        0xbfdb9f9a84e85511ULL, 0xbcceb5a42aeebcdaULL, 0x3fdb9f9a84e854f8ULL,
        0x3feacfd60d0239f1ULL, 0x3ff5097d5454e76eULL, 0xbcd4000000000000ULL}},
      {17,
       3,
       {0x0000000000000000ULL, 0xbfe16d3f0160d1e8ULL, 0xbfe2812b4d36d76aULL,
        0xbfe7b38f9cbf29f0ULL, 0xbfe9b7baaa67c087ULL, 0xbfe7b38f9cbf29fbULL,
        0xbfe2812b4d36d774ULL, 0xbfe16d3f0160d202ULL, 0x0000000000000000ULL}},
      {18,
       1,
       {0x0000000000000000ULL, 0x3fd4165aee4c300eULL, 0x3fec4fe5ad071abaULL,
        0x3fe5f9e410993991ULL, 0x3cd045f46356f32cULL, 0xbfe5f9e41099398eULL,
        0xbfec4fe5ad071ac1ULL, 0xbfd4165aee4c304fULL, 0xbcf5ef627aa7ca7cULL}},
      {18,
       2,
       {0xbcb0000000000000ULL, 0xbff305c0f40d50aeULL, 0xbfd1890d9150554fULL,
        0x3fdf72601214a0d6ULL, 0x3fe99a45887a6fd1ULL, 0x3fdf72601214a0f9ULL,
        0xbfd1890d9150552aULL, 0xbff305c0f40d50a6ULL, 0xbcb0000000000000ULL}},
      {18,
       3,
       {0x0000000000000000ULL, 0xbfee2572ef823198ULL, 0xbfee64b5261df033ULL,
        0xbfe4af72841e39f4ULL, 0xbcd02d6063cc8f6eULL, 0x3fe4af72841e39efULL,
        0x3fee64b5261df035ULL, 0x3fee2572ef8231adULL, 0xb9b0000000000000ULL}},
      {19,
       1,
       {0x0000000000000000ULL, 0x3fe8917b1fa24e3eULL, 0x3febd9e3f8b9790cULL,
        0xbfc591ee30a9d7c2ULL, 0xbfe98b7e3a74a28bULL, 0xbfc591ee30a9d80aULL,
        0x3febd9e3f8b97906ULL, 0x3fe8917b1fa24e58ULL, 0x3cf7bd01a9149ad4ULL}},
      {19,
       2,
       {0x0000000000000000ULL, 0xbfec9e05bdead795ULL, 0x3fdca9b1cba0ea46ULL,
        0x3fe9e68feb6f30a0ULL, 0x3cd11eb05145df25ULL, 0xbfe9e68feb6f30a1ULL,
        0xbfdca9b1cba0ea5bULL, 0x3fec9e05bdead77aULL, 0x0000000000000000ULL}},
      {19,
       3,
       {0x0000000000000000ULL, 0xbff37e9d89bdeaedULL, 0xbfe9091210908bccULL,
        0x3fce8fa52f4be348ULL, 0x3fe9ae5ee12a3fb0ULL, 0x3fce8fa52f4be393ULL,
        0xbfe9091210908bc3ULL, 0xbff37e9d89bdeaf3ULL, 0x39a0000000000000ULL}},
      {20,
       1,
       {0x0000000000000000ULL, 0x3ff1b2b923246400ULL, 0x3fd63affaf74ae0fULL,
        0xbfea1ae32e975e44ULL, 0xbcd208cc174f6469ULL, 0x3fea1ae32e975e50ULL,
        0xbfd63affaf74ade7ULL, 0xbff1b2b92324640aULL, 0xbcf9969dcfcf8458ULL}},
      {20,
       2,
       {0xbcc8000000000000ULL, 0xbfde344b38233a64ULL, 0x3fed206b7c8d4c2dULL,
        0x3fc0cea18349442dULL, 0xbfe996ea70c9a070ULL, 0x3fc0cea1834943eeULL,
        0x3fed206b7c8d4c33ULL, 0xbfde344b38233a1fULL, 0xbcc8000000000000ULL}},
      {20,
       3,
       {0x0000000000000000ULL, 0xbff55e02deb402b2ULL, 0xbfc5c5713153db79ULL,
        0x3fea92af5f80ab1cULL, 0x3cd1f2a7790a01f8ULL, 0xbfea92af5f80ab27ULL,
        0x3fc5c5713153db24ULL, 0x3ff55e02deb402b2ULL, 0xb9a0000000000000ULL}},
  };
  auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
  for (const auto& g : kGolden) {
    const std::vector<double> ours_cp = tiegcm::HoughAlfk(g.n, g.m);
    for (int j = 0; j <= 8; ++j) {
      const double theta = j * 3.141592653589793 / 8.0;
      EXPECT_EQ(bits(tiegcm::HoughLfpt(g.n, g.m, theta, ours_cp)),
                g.pb_bits[static_cast<std::size_t>(j)])
          << "n=" << g.n << " m=" << g.m << " j=" << j;
      if (HasFailure()) break;
    }
    if (HasFailure()) break;
  }
}

// bgrddata three-part month/hour/day interpolation (mk_bgrddata). Table is constructed analytically:
// t = 100*m + 10*h + i (0-based m/h), zero outside months 0 and 1.
// Expected values are computed by hand from the same formula using DOUBLE_EQ (allowing ~1 ULP libm/evaluation variance).
TEST(BgrddataInterp, DayAndHourBranchesMatchHandComputation) {
  tiegcm::BgrdTable table;
  table.nlon = 4;
  table.nlat = 2;
  const std::size_t n = static_cast<std::size_t>(4 * 2 * 12 * 24);
  table.z.assign(n, 0.0);
  table.t.assign(n, 0.0);
  table.u.assign(n, 0.0);
  table.v.assign(n, 0.0);
  // Matches production at(): Fortran column-major, i fastest (file byte order).
  auto at = [&](std::vector<double>& f, int i, int j, int m, int h) -> double& {
    return f[(
        ((static_cast<std::size_t>(h) * 12 + static_cast<std::size_t>(m)) * 2 +
         static_cast<std::size_t>(j)) *
            4 +
        static_cast<std::size_t>(i))];
  };
  for (int m = 0; m < 12; ++m)
    for (int h = 0; h < 24; ++h)
      for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 4; ++i) {
          at(table.t, i, j, m, h) =
              100.0 * m + 10.0 * h + static_cast<double>(i);
          at(table.z, i, j, m, h) = 2.0 * at(table.t, i, j, m, h);
          at(table.u, i, j, m, h) = 3.0 * at(table.t, i, j, m, h);
          at(table.v, i, j, m, h) = 4.0 * at(table.t, i, j, m, h);
        }
  // iday=20: Jan (15) < 20 < Feb (46), difday=31, dayint=5;
  // 00:30 -> hour frac=0.5. t(0,0) = lerp(lerp(0,10), lerp(100,110)) = 21.129...
  {
    auto out = tiegcm::InterpBgrddata(table, 20, 0, 30, 0, 8);
    ASSERT_TRUE(out.has_value()) << out.error();
    EXPECT_DOUBLE_EQ(out->t[0 * 8 + (0 + 2)], 5.0 + 100.0 * (5.0 / 31.0));
    // Halo columns are periodic copies: [0,1]<-[4,5] (file cols 2,3), [6,7]<-[2,3] (file cols 0,1).
    EXPECT_DOUBLE_EQ(out->t[0 * 8 + 0], out->t[0 * 8 + 4]);
    EXPECT_DOUBLE_EQ(out->t[0 * 8 + 1], out->t[0 * 8 + 5]);
    EXPECT_DOUBLE_EQ(out->t[0 * 8 + 6], out->t[0 * 8 + 2]);
    EXPECT_DOUBLE_EQ(out->t[0 * 8 + 7], out->t[0 * 8 + 3]);
    EXPECT_DOUBLE_EQ(out->t[1 * 8 + 0], out->t[1 * 8 + 4]);
  }
  // iday=15: exact midpoint of Jan, skipping monthly interpolation and leaving only hourly interpolation.
  {
    auto out = tiegcm::InterpBgrddata(table, 15, 0, 30, 0, 8);
    ASSERT_TRUE(out.has_value()) << out.error();
    // Current month = Jan: lerp(0, 10, frac=0.5) = 5.
    EXPECT_DOUBLE_EQ(out->t[0 * 8 + 2], 5.0);
  }
  // iday=360: Dec wrap-around. cur=Dec(11), nxt=Jan(0), difday=31, dayint=11.
  // t = lerp(Dec hourly, Jan hourly): Dec: lerp(1100,1110,.5)=1105;
  // Jan: lerp(0,10,.5)=5; monthly: 1105 + (5-1105)*(11/31).
  {
    auto out = tiegcm::InterpBgrddata(table, 360, 0, 30, 0, 8);
    ASSERT_TRUE(out.has_value()) << out.error();
    EXPECT_DOUBLE_EQ(out->t[0 * 8 + 2],
                     1105.0 + (5.0 - 1105.0) * (11.0 / 31.0));
  }
  // Exact hour (isecs==0): skip hourly interpolation and take the on-the-hour field directly.
  {
    auto out = tiegcm::InterpBgrddata(table, 20, 6, 0, 0, 8);
    ASSERT_TRUE(out.has_value()) << out.error();
    // hour=6 exact: current month 60, next month 160; monthly 60 + (160-60)*(5/31).
    EXPECT_DOUBLE_EQ(out->t[0 * 8 + 2], 60.0 + 100.0 * (5.0 / 31.0));
  }
}
