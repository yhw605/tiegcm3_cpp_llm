// Main loop: clock, wrhist times, lower boundary updates, and itp/itc swap.
// The temperature equation itself is covered by tiegcm_test_temperature; here we only check that hooks stop when workspace is missing.
#include <gtest/gtest.h>
#include <mpi.h>
#include <netcdf.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "addiag.h"
#include "calendar.h"
#include "dispose.h"
#include "hidra.h"
#include "constants.h"
#include "domain.h"
#include "dynamics_step.h"
#include "grid.h"
#include "gswm.h"
#include "halo.h"
#include "history.h"
#include "history_meta.h"
#include "input.h"
#include "local_comm.h"
#include "loop.h"
#include "lower_boundary.h"
#include "model_time.h"
#include "state.h"
#include "temperature.h"
#include "temperature_step.h"
#include "test_data.h"

namespace {

using tiegcm::AddDiagnostics;
using tiegcm::AddSeconds;
using tiegcm::AdvanceCalendar;
using tiegcm::AdvanceDynamics;
using tiegcm::ApplyLowerBoundary;
using tiegcm::BackgroundGeopotential;
using tiegcm::CalendarOf;
using tiegcm::CalendarState;
using tiegcm::CalendarTick;
using tiegcm::DefineFixedHistory;
using tiegcm::DerivedConstants;
using tiegcm::Domain;
using tiegcm::ExchangeLowerBoundaries;
using tiegcm::DynamicsStepConfig;
using tiegcm::Field;
using tiegcm::Grid;
using tiegcm::GridSpec;
using tiegcm::GswmClimatology;
using tiegcm::HistoryCursor;
using tiegcm::HistoryNotes;
using tiegcm::HistoryDue;
using tiegcm::HistoryPlacement;
using tiegcm::HistorySpec;
using tiegcm::HistoryWindow;
using tiegcm::HistoryVolumePath;
using tiegcm::IsGregorianLeap;
using tiegcm::LoopHooks;
using tiegcm::LowerBoundaries;
using tiegcm::ModelComm;
using tiegcm::LowerBoundary;
using tiegcm::ModelTime;
using tiegcm::ModelTimeFromSeconds;
using tiegcm::PlaceHistoryFrame;
using tiegcm::RunTimeLoop;
using tiegcm::SolarDeclination;
using tiegcm::State;
using tiegcm::StepRecord;
using tiegcm::Surface;
using tiegcm::StoreTemperatureBoundary;
using tiegcm::TemperatureHooks;
using tiegcm::TemperatureStepConfig;
using tiegcm::ThermalWorkspace;
using tiegcm::TimeLoop;
using tiegcm::UpdateLowerBoundary;
using tiegcm::WriteDecision;
using tiegcm::testing::ConfigAvailable;
using tiegcm::testing::LoadTestInput;
using tiegcm::testing::NetcdfFile;
using tiegcm::testing::ReadDoubleVariable;
using tiegcm::testing::ScratchDir;

ModelTime At(int day, int hour, int minute, int second) {
  return ModelTime{day, hour, minute, second};
}

HistorySpec Series(ModelTime start, ModelTime stop, ModelTime interval) {
  HistorySpec spec;
  spec.series.push_back(HistoryWindow{start, stop, interval});
  return spec;
}

TimeLoop OneDay() {
  TimeLoop loop;
  loop.start = At(81, 0, 0, 0);
  loop.step_seconds = 30;
  loop.nstep = 2880;
  loop.primary = Series(At(81, 0, 0, 0), At(82, 0, 0, 0), At(0, 6, 0, 0));
  loop.secondary = Series(At(81, 3, 0, 0), At(82, 0, 0, 0), At(0, 3, 0, 0));
  loop.echo_source = true;
  return loop;
}

Grid CoarseGrid() {
  GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = Grid::FromSpec(spec);
  if (!grid) {
    throw std::runtime_error(grid.error());
  }
  return *grid;
}

const StepRecord* Find(const std::vector<StepRecord>& rows, int istep) {
  for (const StepRecord& row : rows) {
    if (row.istep == istep) {
      return &row;
    }
  }
  return nullptr;
}

int Count(const std::vector<StepRecord>& rows, bool primary) {
  int n = 0;
  for (const StepRecord& row : rows) {
    n += primary ? row.primary : row.secondary;
  }
  return n;
}

GswmClimatology FlatTide(int nlon, int nlat, double tn) {
  GswmClimatology clim;
  clim.nlon = nlon;
  clim.nlat = nlat;
  const std::size_t n =
      static_cast<std::size_t>(nlon) * static_cast<std::size_t>(nlat) * 12 * 24;
  clim.z.assign(n, 0);
  clim.tn.assign(n, tn);
  clim.un.assign(n, 0);
  clim.vn.assign(n, 0);
  return clim;
}

TEST(CalendarDay, GregorianLeapYears) {
  EXPECT_TRUE(IsGregorianLeap(2000));
  EXPECT_TRUE(IsGregorianLeap(2024));
  EXPECT_FALSE(IsGregorianLeap(1900));
  EXPECT_FALSE(IsGregorianLeap(2023));
}

TEST(CalendarDay, MonthDayMapsTheYearDayToTheCalendar) {
  int month = 0;
  int day = 0;
  tiegcm::MonthDay(2002, 81, &month, &day);
  EXPECT_EQ(month, 3);
  EXPECT_EQ(day, 22);
  tiegcm::MonthDay(2002, 365, &month, &day);
  EXPECT_EQ(month, 12);
  EXPECT_EQ(day, 31);
  tiegcm::MonthDay(2024, 60, &month, &day);
  EXPECT_EQ(month, 2);
  EXPECT_EQ(day, 29);
  tiegcm::MonthDay(2023, 60, &month, &day);
  EXPECT_EQ(month, 3);
  EXPECT_EQ(day, 1);
}

TEST(CalendarDay, OneDayRunDoesNotCrossTheYearAndMatchesSfeps) {
  const CalendarTick held = AdvanceCalendar(CalendarState{2002, 81}, 1, 30);
  EXPECT_FALSE(held.advanced);
  EXPECT_EQ(held.now.year, 2002);
  EXPECT_EQ(held.now.day, 81);
  EXPECT_DOUBLE_EQ(held.sfeps, DerivedConstants::SolarDistanceFactor(81));
  const CalendarTick midnight =
      AdvanceCalendar(CalendarState{2002, 81}, 2880, 30);
  EXPECT_TRUE(midnight.advanced);
  EXPECT_EQ(midnight.now.day, 82);
  EXPECT_EQ(midnight.now.year, 2002);
  EXPECT_DOUBLE_EQ(midnight.sfeps, DerivedConstants::SolarDistanceFactor(82));
  double sin_dec = 0;
  double cos_dec = 0;
  SolarDeclination(82, &sin_dec, &cos_dec);
  EXPECT_DOUBLE_EQ(midnight.sin_declination, sin_dec);
  EXPECT_DOUBLE_EQ(midnight.cos_declination, cos_dec);
}

TEST(CalendarDay, FoldedDayMatchesTheGregorianYearLength) {
  const CalendarState common = CalendarOf(CalendarState{2023, 365}, 366, true);
  EXPECT_EQ(common.year, 2024);
  EXPECT_EQ(common.day, 1);
  const CalendarState leap = CalendarOf(CalendarState{2024, 366}, 367, true);
  EXPECT_EQ(leap.year, 2025);
  EXPECT_EQ(leap.day, 1);
  const CalendarState century = CalendarOf(CalendarState{1900, 365}, 366, true);
  EXPECT_EQ(century.year, 1901);
  EXPECT_EQ(century.day, 1);
  const CalendarState quad = CalendarOf(CalendarState{2000, 366}, 367, true);
  EXPECT_EQ(quad.year, 2001);
  EXPECT_EQ(quad.day, 1);
  const CalendarState held = CalendarOf(CalendarState{2002, 81}, 81, true);
  EXPECT_EQ(held.year, 2002);
  EXPECT_EQ(held.day, 81);
  const CalendarState next = CalendarOf(CalendarState{2002, 81}, 82, true);
  EXPECT_EQ(next.year, 2002);
  EXPECT_EQ(next.day, 82);
  EXPECT_DOUBLE_EQ(DerivedConstants::SolarDistanceFactor(held.day),
                   DerivedConstants::SolarDistanceFactor(81));
  EXPECT_DOUBLE_EQ(DerivedConstants::SolarDistanceFactor(next.day),
                   DerivedConstants::SolarDistanceFactor(82));
  EXPECT_EQ(CalendarOf(CalendarState{2023, 365}, 366, false).year, 2023);
  EXPECT_EQ(CalendarOf(CalendarState{2023, 365}, 366, false).day, 366);
}

TEST(CalendarDay, YearRollUsesTheGregorianLength) {
  const CalendarTick common =
      AdvanceCalendar(CalendarState{2023, 365}, 2880, 30);
  EXPECT_EQ(common.now.year, 2024);
  EXPECT_EQ(common.now.day, 1);
  const CalendarTick leap = AdvanceCalendar(CalendarState{2024, 366}, 2880, 30);
  EXPECT_EQ(leap.now.year, 2025);
  EXPECT_EQ(leap.now.day, 1);
  const CalendarTick century =
      AdvanceCalendar(CalendarState{1900, 365}, 2880, 30);
  EXPECT_EQ(century.now.year, 1901);
  EXPECT_EQ(century.now.day, 1);
  const CalendarTick quad = AdvanceCalendar(CalendarState{2000, 366}, 2880, 30);
  EXPECT_EQ(quad.now.year, 2001);
  EXPECT_EQ(quad.now.day, 1);
}

TEST(ModelTime, YearDoesNotParticipateInSecondsArithmetic) {
  // §7-13: year does not participate in Seconds/subtraction/FromSeconds/AddSeconds—the timeline
  // remains yearless relative seconds; year is only populated by loop via CalendarOf.
  ModelTime a = At(81, 0, 0, 0);
  a.year = 2023;
  ModelTime b = At(82, 0, 0, 0);
  b.year = 2024;
  EXPECT_EQ(a.Seconds(), 81 * 86400LL);
  EXPECT_EQ(b - a, 86400LL);
  EXPECT_EQ(ModelTimeFromSeconds(86400LL).year, 0);
  EXPECT_EQ(AddSeconds(a, 30).year, 0);
  EXPECT_EQ(AddSeconds(a, 30).day, 81);
}

TEST(ModelTime, AddSecondsRollsTheDay) {
  EXPECT_EQ(ModelTimeFromSeconds(0).day, 0);
  EXPECT_EQ(ModelTimeFromSeconds(0).hour, 0);
  const ModelTime next = AddSeconds(At(81, 23, 59, 30), 30);
  EXPECT_EQ(next.day, 82);
  EXPECT_EQ(next.hour, 0);
  EXPECT_EQ(next.minute, 0);
  EXPECT_EQ(next.second, 0);
  EXPECT_EQ(AddSeconds(At(81, 0, 0, 0), 30 * 720).hour, 6);
}

TEST(HistoryDue, OneDayPrimaryAndSecondary) {
  const TimeLoop loop = OneDay();
  const WriteDecision echo = HistoryDue(0, loop.start, loop.step_seconds,
                                        loop.primary, loop.secondary, true);
  EXPECT_TRUE(echo.primary);
  EXPECT_TRUE(echo.new_primary_series);
  EXPECT_FALSE(echo.secondary);

  const WriteDecision hour = HistoryDue(120, At(81, 1, 0, 0), loop.step_seconds,
                                        loop.primary, loop.secondary, true);
  EXPECT_FALSE(hour.Any());

  const WriteDecision three =
      HistoryDue(360, At(81, 3, 0, 0), loop.step_seconds, loop.primary,
                 loop.secondary, true);
  EXPECT_FALSE(three.primary);
  EXPECT_TRUE(three.secondary);
  EXPECT_TRUE(three.new_secondary_series);

  const WriteDecision six = HistoryDue(720, At(81, 6, 0, 0), loop.step_seconds,
                                       loop.primary, loop.secondary, true);
  EXPECT_TRUE(six.primary);
  EXPECT_FALSE(six.new_primary_series);
  EXPECT_TRUE(six.secondary);

  const WriteDecision stop =
      HistoryDue(2880, At(82, 0, 0, 0), loop.step_seconds, loop.primary,
                 loop.secondary, true);
  EXPECT_TRUE(stop.primary);
  EXPECT_TRUE(stop.secondary);

  const WriteDecision quiet = HistoryDue(0, loop.start, loop.step_seconds,
                                         loop.primary, loop.secondary, false);
  EXPECT_FALSE(quiet.Any());
}

// Multiple time windows (wrfhist.F): contiguous windows share the boundary frame; nothing is written in gaps.
// Expected values checked item-by-item against an independently transcribed Python replica (runs/oneday/check_wrhist.py).
TEST(HistoryDue, ContiguousWindowsShareTheBoundaryFrame) {
  TimeLoop loop;
  loop.start = At(81, 0, 0, 0);
  loop.step_seconds = 1800;
  loop.nstep = 4;
  loop.primary.series = {
      HistoryWindow{At(81, 0, 0, 0), At(81, 1, 0, 0), At(0, 0, 30, 0)},
      HistoryWindow{At(81, 1, 0, 0), At(81, 2, 0, 0), At(0, 1, 0, 0)}};
  loop.echo_source = true;
  const WriteDecision echo =
      HistoryDue(0, loop.start, loop.step_seconds, loop.primary,
                 loop.secondary, loop.echo_source);
  EXPECT_TRUE(echo.primary);
  EXPECT_TRUE(echo.new_primary_series);
  EXPECT_EQ(echo.primary_series, 0);
  const WriteDecision first =
      HistoryDue(1, At(81, 0, 30, 0), loop.step_seconds, loop.primary,
                 loop.secondary, loop.echo_source);
  EXPECT_TRUE(first.primary);
  EXPECT_FALSE(first.new_primary_series);
  EXPECT_EQ(first.primary_series, 0);
  // Boundary frame belongs to the first series (Fortran primloop hits and exits first).
  const WriteDecision boundary =
      HistoryDue(2, At(81, 1, 0, 0), loop.step_seconds, loop.primary,
                 loop.secondary, loop.echo_source);
  EXPECT_TRUE(boundary.primary);
  EXPECT_FALSE(boundary.new_primary_series);
  EXPECT_EQ(boundary.primary_series, 0);
  const WriteDecision gap =
      HistoryDue(3, At(81, 1, 30, 0), loop.step_seconds, loop.primary,
                 loop.secondary, loop.echo_source);
  EXPECT_FALSE(gap.Any());
  EXPECT_EQ(gap.primary_series, -1);
  // Start of second series + one interval: wrfhist corner branch opens a new volume.
  const WriteDecision second =
      HistoryDue(4, At(81, 2, 0, 0), loop.step_seconds, loop.primary,
                 loop.secondary, loop.echo_source);
  EXPECT_TRUE(second.primary);
  EXPECT_TRUE(second.new_primary_series);
  EXPECT_EQ(second.primary_series, 1);
}

TEST(HistoryDue, GapBetweenWindowsWritesNothing) {
  TimeLoop loop;
  loop.start = At(81, 0, 0, 0);
  loop.step_seconds = 1800;
  loop.nstep = 4;
  loop.primary.series = {
      HistoryWindow{At(81, 0, 0, 0), At(81, 0, 30, 0), At(0, 0, 30, 0)},
      HistoryWindow{At(81, 1, 30, 0), At(81, 2, 0, 0), At(0, 0, 30, 0)}};
  loop.echo_source = true;
  const WriteDecision in_gap =
      HistoryDue(2, At(81, 1, 0, 0), loop.step_seconds, loop.primary,
                 loop.secondary, loop.echo_source);
  EXPECT_FALSE(in_gap.Any());
  EXPECT_EQ(in_gap.primary_series, -1);
  // Disjoint start of the second group begins a new series.
  const WriteDecision start =
      HistoryDue(3, At(81, 1, 30, 0), loop.step_seconds, loop.primary,
                 loop.secondary, loop.echo_source);
  EXPECT_TRUE(start.primary);
  EXPECT_TRUE(start.new_primary_series);
  EXPECT_EQ(start.primary_series, 1);
  const WriteDecision inside =
      HistoryDue(4, At(81, 2, 0, 0), loop.step_seconds, loop.primary,
                 loop.secondary, loop.echo_source);
  EXPECT_TRUE(inside.primary);
  EXPECT_FALSE(inside.new_primary_series);
  EXPECT_EQ(inside.primary_series, 1);
}

TEST(HistoryVolume, FirstFileKeepsTheGivenPath) {
  const std::filesystem::path first("runs/oneday/prim_6h_noE.nc");
  EXPECT_EQ(HistoryVolumePath(first, 0), first);
  EXPECT_EQ(HistoryVolumePath(first, 1),
            std::filesystem::path("runs/oneday/prim_6h_noE_2.nc"));
  EXPECT_EQ(HistoryVolumePath(std::filesystem::path("prim"), 2),
            std::filesystem::path("prim_3"));
}

TEST(HistoryVolume, RollsWhenTheFileReachesTheCap) {
  HistoryCursor cursor;
  const HistoryPlacement first = PlaceHistoryFrame(&cursor, true, 2);
  EXPECT_EQ(first.volume, 0);
  EXPECT_TRUE(first.new_file);
  const HistoryPlacement second = PlaceHistoryFrame(&cursor, false, 2);
  EXPECT_EQ(second.volume, 0);
  EXPECT_FALSE(second.new_file);
  const HistoryPlacement third = PlaceHistoryFrame(&cursor, false, 2);
  EXPECT_EQ(third.volume, 1);
  EXPECT_TRUE(third.new_file);
  const HistoryPlacement fourth = PlaceHistoryFrame(&cursor, false, 2);
  EXPECT_EQ(fourth.volume, 1);
  EXPECT_FALSE(fourth.new_file);
  EXPECT_EQ(cursor.frames, 2);
}

TEST(HistoryVolume, ALaterSeriesOpensTheNextVolumeOnce) {
  HistoryCursor cursor;
  const HistoryPlacement first = PlaceHistoryFrame(&cursor, true, 10);
  EXPECT_EQ(first.volume, 0);
  const HistoryPlacement next = PlaceHistoryFrame(&cursor, true, 10);
  EXPECT_EQ(next.volume, 1);
  EXPECT_TRUE(next.new_file);
  EXPECT_EQ(cursor.frames, 1);
}

TEST(HistoryVolume, OneDayScheduleStaysOnTheFirstFile) {
  HistoryCursor primary;
  HistoryCursor secondary;
  const TimeLoop loop = OneDay();
  for (int istep = 0; istep <= loop.nstep; ++istep) {
    const ModelTime time = AddSeconds(loop.start, istep * loop.step_seconds);
    const WriteDecision due = HistoryDue(istep, time, loop.step_seconds,
                                         loop.primary, loop.secondary, true);
    if (due.primary) {
      const HistoryPlacement placed =
          PlaceHistoryFrame(&primary, due.new_primary_series, 10);
      EXPECT_EQ(placed.volume, 0);
    }
    if (due.secondary) {
      const HistoryPlacement placed =
          PlaceHistoryFrame(&secondary, due.new_secondary_series, 10);
      EXPECT_EQ(placed.volume, 0);
    }
  }
  EXPECT_EQ(primary.frames, 5);
  EXPECT_EQ(secondary.frames, 8);
}

TEST(RunTimeLoop, OneDayWriteTimes) {
  const Grid grid = CoarseGrid();
  State state(grid);
  const TimeLoop loop = OneDay();
  auto written = RunTimeLoop(loop, &state, {});
  ASSERT_TRUE(written.has_value()) << written.error();
  EXPECT_EQ(Count(*written, true), 5);
  EXPECT_EQ(Count(*written, false), 8);
  const StepRecord* first = Find(*written, 0);
  const StepRecord* sec = Find(*written, 360);
  const StepRecord* both = Find(*written, 720);
  const StepRecord* last = Find(*written, 2880);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(sec, nullptr);
  ASSERT_NE(both, nullptr);
  ASSERT_NE(last, nullptr);
  EXPECT_TRUE(first->primary);
  EXPECT_FALSE(first->secondary);
  EXPECT_EQ(sec->time.hour, 3);
  EXPECT_FALSE(sec->primary);
  EXPECT_TRUE(sec->secondary);
  EXPECT_TRUE(both->primary);
  EXPECT_TRUE(both->secondary);
  EXPECT_EQ(last->time.day, 82);
  EXPECT_EQ(last->time.hour, 0);
}

TEST(RunTimeLoop, OneDayJsonMatchesTheSchedule) {
  if (!ConfigAvailable()) {
    GTEST_SKIP() << "缺少一天算例 JSON";
  }
  auto input = LoadTestInput();
  ASSERT_TRUE(input.has_value()) << input.error();
  const TimeLoop loop = OneDay();
  EXPECT_EQ(input->nstep, loop.nstep);
  EXPECT_EQ(input->step_seconds, loop.step_seconds);
  ASSERT_EQ(loop.primary.series.size(), 1);
  ASSERT_EQ(loop.secondary.series.size(), 1);
  EXPECT_EQ(input->primary.series.front().start.Seconds(),
            loop.primary.series.front().start.Seconds());
  EXPECT_EQ(input->primary.series.front().stop.Seconds(),
            loop.primary.series.front().stop.Seconds());
  EXPECT_EQ(input->primary.series.front().interval.Seconds(),
            loop.primary.series.front().interval.Seconds());
  EXPECT_EQ(input->secondary.series.front().start.Seconds(),
            loop.secondary.series.front().start.Seconds());
  EXPECT_EQ(input->secondary.series.front().stop.Seconds(),
            loop.secondary.series.front().stop.Seconds());
  EXPECT_EQ(input->secondary.series.front().interval.Seconds(),
            loop.secondary.series.front().interval.Seconds());
}

TEST(RunTimeLoop, OrderSwapAndWriteLevel) {
  const Grid grid = CoarseGrid();
  State state(grid);
  state.tn(1, 3, 3, state.itp) = 1;
  state.tn(1, 3, 3, state.itc) = 0;
  const int source_level = state.itp;
  const int updated_level = state.itc;

  TimeLoop loop;
  loop.start = At(81, 23, 59, 30);
  loop.step_seconds = 30;
  loop.nstep = 1;
  loop.primary = Series(loop.start, At(82, 0, 0, 0), At(0, 0, 0, 30));
  loop.echo_source = true;

  std::string order;
  int seen_source = -1;
  int seen_update = -1;
  LoopHooks hooks;
  hooks.prepare = [&](int, ModelTime) {
    order += "p";
    return std::expected<void, std::string>{};
  };
  hooks.potential = [&](int, ModelTime, State*) {
    order += "u";
    return std::expected<void, std::string>{};
  };
  hooks.step = [&](int, ModelTime, State* fields) {
    order += "s";
    fields->tn(1, 3, 3, fields->itc) = fields->tn(1, 3, 3, fields->itp) + 1;
    return std::expected<void, std::string>{};
  };
  hooks.dynamo = [&](int, ModelTime, State*) {
    order += "d";
    return std::expected<void, std::string>{};
  };
  hooks.write = [&](int istep, ModelTime, int level, const WriteDecision&,
                    const State& fields) {
    order += "w";
    if (istep == 0) {
      seen_source = static_cast<int>(fields.tn(1, 3, 3, level));
      EXPECT_EQ(level, source_level);
    } else {
      seen_update = static_cast<int>(fields.tn(1, 3, 3, level));
      EXPECT_EQ(level, updated_level);
    }
    return std::expected<void, std::string>{};
  };
  hooks.halo = [&](State*) {
    order += "h";
    return std::expected<void, std::string>{};
  };

  auto written = RunTimeLoop(loop, &state, hooks);
  ASSERT_TRUE(written.has_value()) << written.error();
  EXPECT_EQ(order, "wpusdwh");
  EXPECT_EQ(seen_source, 1);
  EXPECT_EQ(seen_update, 2);
  EXPECT_EQ(state.itp, updated_level);
  EXPECT_EQ(state.tn(1, 3, 3, state.itp), 2);
  EXPECT_EQ(AddSeconds(loop.start, 30).day, 82);

  state.tn(1, 3, 3, state.itp) = 10;
  loop.nstep = 3;
  loop.echo_source = false;
  loop.primary.series.front().interval = At(0, 1, 0, 0);
  hooks = {};
  hooks.step = [](int, ModelTime, State* fields) {
    fields->tn(1, 3, 3, fields->itc) = fields->tn(1, 3, 3, fields->itp) + 1;
    return std::expected<void, std::string>{};
  };
  auto counted = RunTimeLoop(loop, &state, hooks);
  ASSERT_TRUE(counted.has_value()) << counted.error();
  EXPECT_TRUE(counted->empty());
  EXPECT_DOUBLE_EQ(state.tn(1, 3, 3, state.itp), 13);
}

TEST(RunTimeLoop, FailedStepDoesNotSwap) {
  const Grid grid = CoarseGrid();
  State state(grid);
  const int before = state.itp;
  TimeLoop loop;
  loop.start = At(81, 0, 0, 0);
  loop.step_seconds = 30;
  loop.nstep = 1;
  loop.echo_source = false;
  LoopHooks hooks;
  hooks.step = [](int, ModelTime, State*) -> std::expected<void, std::string> {
    return std::unexpected("step failed");
  };
  auto ran = RunTimeLoop(loop, &state, hooks);
  EXPECT_FALSE(ran.has_value());
  EXPECT_EQ(state.itp, before);

  hooks.step = [](int, ModelTime, State*) {
    return std::expected<void, std::string>{};
  };
  hooks.halo = [](State*) -> std::expected<void, std::string> {
    return std::unexpected("halo failed");
  };
  auto halo = RunTimeLoop(loop, &state, hooks);
  EXPECT_FALSE(halo.has_value());
  EXPECT_EQ(state.itp, before);
}

TEST(RunTimeLoop, PeriodicPointsAfterSwap) {
  const Grid grid = CoarseGrid();
  auto domain = Domain::Create(grid, 1, 1, 0, 0);
  ASSERT_TRUE(domain.has_value()) << domain.error();
  State state(grid);
  const int nlon = grid.Nlon();
  TimeLoop loop;
  loop.start = At(81, 0, 0, 0);
  loop.step_seconds = 30;
  loop.nstep = 1;
  loop.echo_source = false;
  LoopHooks hooks;
  hooks.step = [nlon](int, ModelTime, State* fields) {
    fields->tn(1, nlon + 1, 3, fields->itc) = 7;
    fields->tn(1, 3, 3, fields->itc) = 9;
    return std::expected<void, std::string>{};
  };
  hooks.halo = [&](State* fields) {
    return tiegcm::FillHalos(grid, *domain, 1, 1, fields);
  };
  auto ran = RunTimeLoop(loop, &state, hooks);
  ASSERT_TRUE(ran.has_value()) << ran.error();
  EXPECT_DOUBLE_EQ(state.tn(1, 1, 3, state.itp), 7);
  EXPECT_DOUBLE_EQ(state.tn(1, grid.Nlonp4() - 1, 3, state.itp), 9);
}

TEST(LowerBoundaryUpdate, FlatTideAddsToBackground) {
  const GswmClimatology tide = FlatTide(2, 2, 11);
  const std::vector<GswmClimatology> tides{tide};
  LowerBoundary boundary;
  const tiegcm::LowerBoundaryForcing forcing{
      &tides, {true, false, false, false}, nullptr, 0, 0};
  auto updated = UpdateLowerBoundary(forcing, 2, 2, At(81, 0, 0, 0), &boundary);
  ASSERT_TRUE(updated.has_value()) << updated.error();
  EXPECT_EQ(boundary.nlonp4, 6);
  EXPECT_DOUBLE_EQ(boundary.tn.front(), 181 + 11);
  EXPECT_DOUBLE_EQ(boundary.un.front(), 0);
  EXPECT_DOUBLE_EQ(boundary.z.front(), tiegcm::LowerBoundaryGeopotential());

  const Grid grid = CoarseGrid();
  State state(grid);
  LowerBoundary held;
  TemperatureStepConfig config;
  config.grid = &grid;
  config.boundary = &held;
  LoopHooks hooks = TemperatureHooks(config);
  hooks.step = [](int, ModelTime, State*) {
    return std::expected<void, std::string>{};
  };
  hooks.halo = {};
  TimeLoop loop;
  loop.start = At(81, 0, 0, 0);
  loop.step_seconds = 30;
  loop.nstep = 1;
  loop.echo_source = false;
  auto ran = RunTimeLoop(loop, &state, hooks);
  ASSERT_TRUE(ran.has_value()) << ran.error();
  EXPECT_DOUBLE_EQ(held.tn.front(), 181);
  EXPECT_EQ(held.tn.size(),
            static_cast<std::size_t>(grid.Nlonp4()) * grid.Nlat());
}

TEST(LowerBoundaryUpdate, ApplyKeepsPreviousTemperatureAndWind) {
  const Grid grid = CoarseGrid();
  ThermalWorkspace work(grid, 1, grid.Nlonp4(), 1, grid.Nlat());
  EXPECT_DOUBLE_EQ(work.z_lbc(3, 3), BackgroundGeopotential());
  work.tlbc(3, 3) = 50;
  work.ulbc(3, 3) = 4;

  LowerBoundary boundary;
  boundary.nlonp4 = grid.Nlonp4();
  boundary.nlat = grid.Nlat();
  const std::size_t n =
      static_cast<std::size_t>(boundary.nlonp4) * boundary.nlat;
  boundary.tn.assign(n, 190);
  boundary.un.assign(n, 12);
  boundary.vn.assign(n, -3);
  boundary.z.assign(n, BackgroundGeopotential() + 40);
  auto applied =
      ApplyLowerBoundary(boundary, 1, grid.Nlonp4(), 1, grid.Nlat(), &work);
  ASSERT_TRUE(applied.has_value()) << applied.error();
  EXPECT_DOUBLE_EQ(work.t_lbc(3, 3), 190);
  EXPECT_DOUBLE_EQ(work.u_lbc(3, 3), 12);
  EXPECT_DOUBLE_EQ(work.v_lbc(3, 3), -3);
  EXPECT_DOUBLE_EQ(work.z_lbc(3, 3), BackgroundGeopotential() + 40);
  EXPECT_DOUBLE_EQ(work.tlbc(3, 3), 50);
  EXPECT_DOUBLE_EQ(work.ulbc(3, 3), 4);

  StoreTemperatureBoundary(1, grid.Nlonp4(), 3, &work);
  EXPECT_DOUBLE_EQ(work.tlbc_nm(3, 3), 50);
  EXPECT_DOUBLE_EQ(work.tlbc(3, 3), 190);

  auto rejected =
      ApplyLowerBoundary(boundary, 1, grid.Nlonp4() + 1, 1, 1, &work);
  EXPECT_FALSE(rejected.has_value());
}

TEST(LowerBoundaryUpdate, GeopotentialStartsAtZLbc) {
  const Grid grid = CoarseGrid();
  State state(grid);
  ThermalWorkspace work(grid, 1, grid.Nlonp4(), 1, grid.Nlat());
  work.z_lbc.Fill(123456);
  const int level = state.itp;
  for (int j = 1; j <= grid.Nlat(); ++j) {
    for (int i = 1; i <= grid.Nlonp4(); ++i) {
      for (int k = 1; k <= grid.Nlevp1(); ++k) {
        state.o1(k, i, j, level) = 1;
        state.tn(k, i, j, level) = 200;
      }
    }
  }
  const tiegcm::DerivedConstants constants(grid, 60, 0);
  AddDiagnostics(constants, grid, level, 1, grid.Nlonp4(), 1, grid.Nlat(),
                 &state, &work);
  EXPECT_DOUBLE_EQ(state.z(1, 4, 5, level), 123456);
  EXPECT_GT(state.z(2, 4, 5, level), state.z(1, 4, 5, level));
}

TEST(TemperatureHooks, PrepareWritesTheNewBoundary) {
  const Grid grid = CoarseGrid();
  State state(grid);
  ThermalWorkspace work(grid, 1, grid.Nlonp4(), 1, grid.Nlat());
  work.tlbc(3, 3) = 50;
  work.ulbc(3, 3) = 4;
  LowerBoundary held;
  TemperatureStepConfig config;
  config.grid = &grid;
  config.boundary = &held;
  config.work = &work;
  LoopHooks hooks = TemperatureHooks(config);
  hooks.step = [](int, ModelTime, State*) {
    return std::expected<void, std::string>{};
  };
  hooks.halo = {};
  TimeLoop loop;
  loop.start = At(81, 0, 0, 0);
  loop.step_seconds = 30;
  loop.nstep = 1;
  loop.echo_source = false;
  auto ran = RunTimeLoop(loop, &state, hooks);
  ASSERT_TRUE(ran.has_value()) << ran.error();
  EXPECT_DOUBLE_EQ(work.t_lbc(3, 3), 181);
  EXPECT_DOUBLE_EQ(work.u_lbc(3, 3), 0);
  EXPECT_DOUBLE_EQ(work.z_lbc(3, 3), BackgroundGeopotential());
  EXPECT_DOUBLE_EQ(work.tlbc(3, 3), 50);
  EXPECT_DOUBLE_EQ(work.ulbc(3, 3), 4);
}

TEST(TemperatureHooks, MissingWorkspaceStopsBeforeSwap) {
  const Grid grid = CoarseGrid();
  State state(grid);
  const int before = state.itp;
  TimeLoop loop;
  loop.start = At(81, 0, 0, 0);
  loop.step_seconds = 30;
  loop.nstep = 1;
  loop.echo_source = false;
  auto ran = RunTimeLoop(loop, &state, TemperatureHooks({}));
  EXPECT_FALSE(ran.has_value());
  EXPECT_EQ(state.itp, before);
}

// 3D members of State must share the 4D fields' domain and halos: ExchangeHalo3d operates
// directly on them; missing one halo layer would write into adjacent allocations, and Field
// does no bounds checking so such bugs would fail silently.
TEST(StateDiagnostics, VolumesShareTheFourDimensionalDomain) {
  const Grid grid = CoarseGrid();
  auto domain = Domain::Create(grid, 4, 2, 1, 1);
  ASSERT_TRUE(domain.has_value()) << domain.error();
  const State state(grid, domain->Lon0(), domain->Lon1(), domain->Lat0(),
                    domain->Lat1());

  const std::array<int, 3> first = {1, domain->Lon0() - 2, domain->Lat0() - 2};
  const std::array<std::size_t, 3> extent = {
      static_cast<std::size_t>(grid.Nlevp1()),
      static_cast<std::size_t>(domain->Lon1() - domain->Lon0() + 5),
      static_cast<std::size_t>(domain->Lat1() - domain->Lat0() + 5)};
  const std::array<int, 4> first4 = {first[0], first[1], first[2], 0};
  const std::array<std::size_t, 4> extent4 = {extent[0], extent[1], extent[2],
                                              2};
  EXPECT_EQ(state.tn.Origin(), first4);
  EXPECT_EQ(state.tn.Extent(), extent4);

  const std::vector<const Field<3>*> volumes = {
      &state.wn,     &state.ui,    &state.vi,   &state.wi,  &state.ex,
      &state.ey,     &state.ez,    &state.etot, &state.ped, &state.hall,
      &state.lam1,   &state.lxx,   &state.lyy,  &state.lxy, &state.lyx,
      &state.n2,     &state.nplus, &state.n2p,  &state.nop, &state.xiop2p,
      &state.xiop2d, &state.fe,    &state.fn};
  EXPECT_EQ(volumes.size(), 23u);
  for (const Field<3>* volume : volumes) {
    EXPECT_EQ(volume->Origin(), first);
    EXPECT_EQ(volume->Extent(), extent);
    EXPECT_DOUBLE_EQ((*volume)(first[0], first[1], first[2]), 0.0);
    EXPECT_DOUBLE_EQ(
        (*volume)(grid.Nlevp1(), domain->Lon1() + 2, domain->Lat1() + 2), 0.0);
  }
}

// Reject when dynamo lacks magnetic geometry, aurora lacks subsolar point, or helium lacks spectral Laplacian.
// Leaving any of the three switches enabled without passing its dependency must return an error rather than running.
// Silently missing sunlons would alter ionization rates. All three enabled switches must error rather than proceed.
TEST(AdvanceDynamics, RejectsPhysicsThatIsNotWiredYet) {
  const Grid grid = CoarseGrid();
  auto domain = Domain::Create(grid, 1, 1, 0, 0);
  ASSERT_TRUE(domain.has_value()) << domain.error();
  State state(grid);
  ThermalWorkspace work(grid, 1, grid.Nlonp4(), 1, grid.Nlat());
  const tiegcm::DerivedConstants constants(grid, 30, 0);

  DynamicsStepConfig config;
  config.day = 81;
  config.constants = &constants;
  config.grid = &grid;
  config.domain = &*domain;
  config.work = &work;
  config.physics.dynamo = false;
  config.physics.aurora = false;
  config.physics.calc_helium = false;

  auto missing = AdvanceDynamics(config, At(81, 0, 0, 0), nullptr);
  ASSERT_FALSE(missing.has_value());
  EXPECT_NE(missing.error().find("工作区"), std::string::npos)
      << missing.error();

  config.physics.dynamo = true;
  auto dynamo = AdvanceDynamics(config, At(81, 0, 0, 0), &state);
  ASSERT_FALSE(dynamo.has_value());
  EXPECT_NE(dynamo.error().find("dynamo"), std::string::npos) << dynamo.error();

  config.physics.dynamo = false;
  config.physics.aurora = true;
  auto aurora = AdvanceDynamics(config, At(81, 0, 0, 0), &state);
  ASSERT_FALSE(aurora.has_value());
  EXPECT_NE(aurora.error().find("aurora"), std::string::npos) << aurora.error();

  // calc_helium=1 can now use the spectral Laplacian, but still rejects if helium_lap is missing:
  // otherwise helium would silently fall back to the pshelb background.
  config.physics.aurora = false;
  config.physics.calc_helium = true;
  auto helium = AdvanceDynamics(config, At(81, 0, 0, 0), &state);
  ASSERT_FALSE(helium.has_value());
  EXPECT_NE(helium.error().find("calc_helium"), std::string::npos)
      << helium.error();

  // lamdas is already wired (WP3-2). Missing derived magnetic fields from magdyn would silently
  // drop an entire source term and must also error, pinning down "config layer forgot magnetic geometry".
  config.physics.calc_helium = false;
  auto no_magnetic = AdvanceDynamics(config, At(81, 0, 0, 0), &state);
  ASSERT_FALSE(no_magnetic.has_value());
  EXPECT_NE(no_magnetic.error().find("magnetic"), std::string::npos)
      << no_magnetic.error();
}

// Default PhysicsSpec matches Fortran defaults (all enabled), so main loop hooks must stop
// unless a degraded config is explicitly given—this also proves TemperatureHooks::step reaches
// AdvanceDynamics rather than wiring temperature and winds separately.
TEST(AdvanceDynamics, HooksDelegateToTheDynamicsEntry) {
  const Grid grid = CoarseGrid();
  auto domain = Domain::Create(grid, 1, 1, 0, 0);
  ASSERT_TRUE(domain.has_value()) << domain.error();
  State state(grid);
  ThermalWorkspace work(grid, 1, grid.Nlonp4(), 1, grid.Nlat());
  const tiegcm::DerivedConstants constants(grid, 30, 0);

  TemperatureStepConfig config;
  config.constants = &constants;
  config.grid = &grid;
  config.domain = &*domain;
  config.work = &work;
  const LoopHooks hooks = TemperatureHooks(config);
  ASSERT_TRUE(static_cast<bool>(hooks.step));
  auto stepped = hooks.step(1, At(81, 0, 0, 0), &state);
  ASSERT_FALSE(stepped.has_value());
  EXPECT_NE(stepped.error().find("dynamo"), std::string::npos)
      << stepped.error();
}

TEST(SecondaryHistoryLbc, NbyteEightDefinesAndWritesDouble) {
  const Grid grid = CoarseGrid();
  auto domain = Domain::Create(grid, 1, 1, 0, 0);
  ASSERT_TRUE(domain.has_value()) << domain.error();
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(ModelComm(), &rank);
  MPI_Comm_size(ModelComm(), &size);

  // Fill the six faces with distinct values so read-back can verify them. Sampling range matches PutSurface.
  std::array<Surface, 6> faces;
  for (int f = 0; f < 6; ++f) {
    faces[static_cast<std::size_t>(f)] =
        Surface(domain->ReadLon0(), domain->ReadLon1(grid.Nlonp4()),
                domain->Lat0(), domain->Lat1());
    faces[static_cast<std::size_t>(f)].Fill(180.0 + f);
  }
  LowerBoundaries lower;
  lower.tlbc = &faces[0];
  lower.ulbc = &faces[1];
  lower.vlbc = &faces[2];
  lower.tlbc_nm = &faces[3];
  lower.ulbc_nm = &faces[4];
  lower.vlbc_nm = &faces[5];

  for (const int nbyte : {4, 8}) {
    const std::string tag = "lbc_nbyte" + std::to_string(nbyte);
    const std::filesystem::path path = ScratchDir() / (tag + ".nc");
    int ncid = -1;
    int lbc_ids[6] = {};
    HistoryNotes notes;
    if (rank == 0) {
      ASSERT_EQ(nc_create(path.c_str(), NC_CLOBBER | NC_NETCDF4, &ncid),
                NC_NOERR);
      int time_id = 0;
      int lon_id = 0;
      int lat_id = 0;
      ASSERT_EQ(nc_def_dim(ncid, "time", NC_UNLIMITED, &time_id), NC_NOERR);
      ASSERT_EQ(nc_def_dim(ncid, "lon", static_cast<size_t>(grid.Nlon()),
                           &lon_id),
                NC_NOERR);
      ASSERT_EQ(nc_def_dim(ncid, "lat", static_cast<size_t>(grid.Nlat()),
                           &lat_id),
                NC_NOERR);
      const std::string defined = DefineFixedHistory(
          ncid, grid, "secondary", notes, &lower, lbc_ids, nbyte);
      ASSERT_TRUE(defined.empty()) << defined;
      // Type assertion: this is the only observable difference of sech_nbyte.
      for (const char* name : {"TLBC", "ULBC", "VLBC", "TLBC_NM", "ULBC_NM",
                               "VLBC_NM"}) {
        int var_id = -1;
        ASSERT_EQ(nc_inq_varid(ncid, name, &var_id), NC_NOERR) << name;
        nc_type xtype = NC_NAT;
        ASSERT_EQ(nc_inq_vartype(ncid, var_id, &xtype), NC_NOERR) << name;
        EXPECT_EQ(xtype, nbyte == 8 ? NC_DOUBLE : NC_FLOAT) << name;
      }
      ASSERT_EQ(nc_enddef(ncid), NC_NOERR);
    }
    const std::string exchanged = ExchangeLowerBoundaries(
        ncid, rank, size, 1, 1, grid, *domain, &lower, lbc_ids, 0, nbyte);
    EXPECT_TRUE(exchanged.empty()) << exchanged;
    if (rank == 0) {
      ASSERT_EQ(nc_close(ncid), NC_NOERR);
      const NetcdfFile file(path);
      ASSERT_TRUE(file.Ok()) << file.Error();
      // Read back frame 0 of TLBC: entire field should equal the face constant, read at double precision.
      const std::vector<size_t> start = {0, 0, 0};
      const std::vector<size_t> count = {
          1, static_cast<size_t>(grid.Nlat()), static_cast<size_t>(grid.Nlon())};
      auto values = ReadDoubleVariable(file, "TLBC", start, count);
      ASSERT_TRUE(values.has_value()) << values.error();
      ASSERT_EQ(values->size(),
                static_cast<size_t>(grid.Nlat() * grid.Nlon()));
      for (const double v : *values) {
        EXPECT_DOUBLE_EQ(v, 180.0);
      }
      std::filesystem::remove(path);
    }
    MPI_Barrier(ModelComm());
  }
}

}  // namespace

// Secondary history LBC group (deflbc secondary branch, nchist.F:2388-2396): when sech_nbyte=8,
// all six faces are defined, packed, transferred, and written as double; default 4 stays float.
// Primary history is always double (def_lbc primary branch always uses NF_DOUBLE, §7-42);
// DefineFixedHistory distinguishes via history_type, and primary callers of ExchangeLowerBoundaries pass 8.
TEST(DisposeScript, PutAndAnnotateLinesMatchFortranFormat) {
  // dispose.F:146-195: hsi put [-P] <disk> : <hpss>/<base>, followed by annotate on the next line;
  // omit -P when hpss_path == /home/<logname> (no subdirectory); deduplicate identical files.
  auto opened = tiegcm::DisposeScript::Open(123, "/home/user/hpss", "user");
  ASSERT_TRUE(opened.has_value()) << opened.error();
  auto logged = opened->Add("ref1_prim_test.nc", "primary history");
  ASSERT_TRUE(logged.has_value()) << logged.error();
  // Adding the same file again is idempotent and does not write a second entry.
  auto again = opened->Add("ref1_prim_test.nc", "primary history");
  ASSERT_TRUE(again.has_value()) << again.error();
  std::ifstream in(opened->path());
  ASSERT_TRUE(in.good());
  std::string content((std::istreambuf_iterator<char>(in)),
                      std::istreambuf_iterator<char>());
  EXPECT_NE(content.find("#!/bin/csh"), std::string::npos);
  EXPECT_NE(content.find("hsi put -P ref1_prim_test.nc : /home/user/hpss/ref1_prim_test.nc"),
            std::string::npos);
  EXPECT_NE(content.find("hsi annotate -A"), std::string::npos);
  // Deduplication: the put line appears only once.
  std::size_t first = content.find("hsi put ");
  EXPECT_NE(first, std::string::npos);
  EXPECT_EQ(content.find("hsi put ", first + 1), std::string::npos);
  in.close();
  std::filesystem::remove(opened->path());
  // Bare path (/home/logname itself) omits -P.
  auto bare = tiegcm::DisposeScript::Open(124, "/home/user", "user");
  ASSERT_TRUE(bare.has_value()) << bare.error();
  auto logged2 = bare->Add("x.nc", "y");
  ASSERT_TRUE(logged2.has_value()) << logged2.error();
  std::ifstream in2(bare->path());
  std::string c2((std::istreambuf_iterator<char>(in2)),
                 std::istreambuf_iterator<char>());
  EXPECT_EQ(c2.find("-P"), std::string::npos);
  in2.close();
  std::filesystem::remove(bare->path());
}

TEST(HistoryNotes, CoupledMageDefaultsToZero) {
  // Fortran hist.F:262-266: 0 for non-GAMERA builds; C++ defaults to 0 and only sets 1 when configured for gamera.
  tiegcm::HistoryNotes notes;
  EXPECT_EQ(notes.coupled_mage, 0);
}

TEST(HidraSlab, PacksNineFieldsInFortranIlistOrder) {
  // ilist = (tn, un, vn, he, o2, o1, no, omega, z), with HE at index 4 (comment order at
  // mage_coupling.F:520 is stale; ilist is authoritative).
  const Grid grid = CoarseGrid();
  auto domain = Domain::Create(grid, 1, 1, 0, 0);
  ASSERT_TRUE(domain.has_value()) << domain.error();
  tiegcm::State state(grid);
  const int itp = state.itp;
  // Fill each field with constant v*1000+k for easy positional verification.
  for (int v = 0; v < 9; ++v) {
    for (int j = domain->Lat0(); j <= domain->Lat1(); ++j) {
      for (int i = domain->Lon0(); i <= domain->Lon1(); ++i) {
        for (int k = 1; k <= grid.Nlevp1(); ++k) {
          const double x = v * 1000.0 + k;
          if (v == 0) state.tn(k, i, j, itp) = x;
          if (v == 1) state.un(k, i, j, itp) = x;
          if (v == 2) state.vn(k, i, j, itp) = x;
          if (v == 3) state.he(k, i, j, itp) = x;
          if (v == 4) state.o2(k, i, j, itp) = x;
          if (v == 5) state.o1(k, i, j, itp) = x;
          if (v == 6) state.no(k, i, j, itp) = x;
          if (v == 7) state.omega(k, i, j, itp) = x;
          if (v == 8) state.z(k, i, j, itp) = x;
        }
      }
    }
  }
  const std::vector<double> slab =
      tiegcm::PackHidraSlab(state, itp, grid, *domain);
  const int nlev = grid.Nlevp1();
  // Pack interior only: ReadLon0/1 (excluding halos), matching Fortran's 3:nlon+2 strip.
  const int nlon =
      domain->ReadLon1(grid.Nlonp4()) - domain->ReadLon0() + 1;
  const int nlat = domain->Lat1() - domain->Lat0() + 1;
  ASSERT_EQ(slab.size(),
            static_cast<std::size_t>(9 * nlev * nlon * nlat));
  // [v][j][i][k], k innermost: first point of first field k=1 -> 0*1000+1; 4th field -> 3000+1.
  EXPECT_DOUBLE_EQ(slab[0], 1.0);
  EXPECT_DOUBLE_EQ(slab[1], 2.0);
  const std::size_t stride =
      static_cast<std::size_t>(nlev * nlon * nlat);
  EXPECT_DOUBLE_EQ(slab[3 * stride], 3001.0);
  EXPECT_DOUBLE_EQ(slab[8 * stride], 8001.0);
  // Advancing i/j within the same field: second longitude k=1 -> 1.
  EXPECT_DOUBLE_EQ(slab[static_cast<std::size_t>(nlev)], 1.0);
}

TEST(PrimaryHistoryLbc, DefinesDoubleRegardlessOfNbyte) {
  const Grid grid = CoarseGrid();
  auto domain = Domain::Create(grid, 1, 1, 0, 0);
  ASSERT_TRUE(domain.has_value()) << domain.error();
  int rank = 0;
  MPI_Comm_rank(ModelComm(), &rank);
  // Primary history ignores sech_nbyte: even passing 4 must yield double.
  const std::filesystem::path path = ScratchDir() / "lbc_primary.nc";
  int ncid = -1;
  int lbc_ids[6] = {};
  HistoryNotes notes;
  std::array<Surface, 6> faces;
  for (int f = 0; f < 6; ++f) {
    faces[static_cast<std::size_t>(f)] =
        Surface(domain->ReadLon0(), domain->ReadLon1(grid.Nlonp4()),
                domain->Lat0(), domain->Lat1());
    faces[static_cast<std::size_t>(f)].Fill(180.0 + f);
  }
  LowerBoundaries lower;
  lower.tlbc = &faces[0];
  lower.ulbc = &faces[1];
  lower.vlbc = &faces[2];
  lower.tlbc_nm = &faces[3];
  lower.ulbc_nm = &faces[4];
  lower.vlbc_nm = &faces[5];
  if (rank == 0) {
    ASSERT_EQ(nc_create(path.c_str(), NC_CLOBBER | NC_NETCDF4, &ncid),
              NC_NOERR);
    int time_id = 0;
    int lon_id = 0;
    int lat_id = 0;
    ASSERT_EQ(nc_def_dim(ncid, "time", NC_UNLIMITED, &time_id), NC_NOERR);
    ASSERT_EQ(nc_def_dim(ncid, "lon", static_cast<size_t>(grid.Nlon()),
                         &lon_id),
              NC_NOERR);
    ASSERT_EQ(nc_def_dim(ncid, "lat", static_cast<size_t>(grid.Nlat()),
                         &lat_id),
              NC_NOERR);
    const std::string defined = DefineFixedHistory(
        ncid, grid, "primary", notes, &lower, lbc_ids, 4);
    ASSERT_TRUE(defined.empty()) << defined;
    for (const char* name : {"TLBC", "ULBC", "VLBC", "TLBC_NM", "ULBC_NM",
                             "VLBC_NM"}) {
      int var_id = -1;
      ASSERT_EQ(nc_inq_varid(ncid, name, &var_id), NC_NOERR) << name;
      nc_type xtype = NC_NAT;
      ASSERT_EQ(nc_inq_vartype(ncid, var_id, &xtype), NC_NOERR) << name;
      EXPECT_EQ(xtype, NC_DOUBLE) << name << " 主历史必须是 double";
    }
    ASSERT_EQ(nc_close(ncid), NC_NOERR);
    std::filesystem::remove(path);
  }
  MPI_Barrier(ModelComm());
}
