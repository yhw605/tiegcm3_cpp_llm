#ifndef TIEGCM_IO_HISTORY_META_H_
#define TIEGCM_IO_HISTORY_META_H_

#include <array>
#include <cstddef>
#include <string>

#include "domain.h"
#include "grid.h"
#include "model_time.h"
#include "surface.h"

namespace tiegcm {

// File header metadata independent of the runtime clock. When delhist_secs < 0
// or potential_model is empty, the corresponding attributes are omitted so
// short test files do not need to fabricate an interval or potential model.
struct HistoryNotes {
  int delhist_secs = -1;
  std::string potential_model;
  // Clock variables (time/year/day/iter/ut/timestep). Omitted as a block when
  // step_seconds <= 0 so short test files need not invent a step size. When
  // calendar_advance>0, year/day wrap ModelTime.day via CalendarOf; otherwise
  // year stays start_year and day stays unwrapped ModelTime.day.
  int start_year = 0;
  ModelTime start;
  int step_seconds = 0;
  // Per-frame provenance scalars: calendar_advance from namelist; ntask_mpi
  // queried from MPI by the writer; coupled_mage: in Fortran this is a
  // compile-time GAMERA flag (hist.F:262-266, 1 for GAMERA builds); C++ has no
  // separate GAMERA build, so it is 1 when physics.gamera is true.
  int calendar_advance = 0;
  int coupled_mage = 0;

  HistoryNotes() = default;
  HistoryNotes(int delhist_secs_in, std::string potential_model_in,
               int start_year_in, ModelTime start_in, int step_seconds_in,
               int calendar_advance_in)
      : delhist_secs(delhist_secs_in),
        potential_model(std::move(potential_model_in)),
        start_year(start_year_in),
        start(start_in),
        step_seconds(step_seconds_in),
        calendar_advance(calendar_advance_in) {}
  // Defined together with the clock below. Unset IMF / Kp / AL use 1e36
  // (Fortran's spval). The two f107 fluxes, hemispheric power, and cross-polar
  // potential are filled per frame by the writer; echo frames have not stepped
  // yet, so IMF is non-missing only when explicit constant values are given.
  std::string source_file;
  std::string output_file;
  double f107 = 0;
  double f107a = 0;
  double hpower = 0;
  double ctpoten = 0;
  double kp = 1.0e36;
  double bximf = 1.0e36;
  double byimf = 1.0e36;
  double bzimf = 1.0e36;
  double swvel = 1.0e36;
  double swden = 1.0e36;
  double al = 1.0e36;
  double colfac = 1.5;
  double joulefac = 1.5;

  // define_ncfile in nchist.F. Empty strings are written as "[none]" (output.F:495-526).
  // ncep/bgrddata inputs are not wired yet and stay empty. see is wired (forcing.see_ncfile).
  struct FilePaths {
    std::string ncep;
    std::string gpi;
    std::string saber;
    std::string tidi;
    std::string bgrddata;
    std::string ctmt;
    std::string amienh;
    std::string amiesh;
    std::string see;
    std::string imf;
    std::string gswm_mi_di;
    std::string gswm_mi_sdi;
    std::string gswm_nm_di;
    std::string gswm_nm_sdi;
  } files;

  // tide(10)/tide2(2) from input.F: semidiurnal and diurnal tide amplitudes and phases.
  std::array<double, 10> sdtide{};
  std::array<double, 2> dtide{};

  // Aurora parameters from output.F:480-487. Kept at 1e36 when uncomputed,
  // matching Fortran's real_init (=spval).
  double e1 = 1.0e36;
  double e2 = 1.0e36;
  double h1 = 1.0e36;
  double h2 = 1.0e36;
  double alfac = 1.0e36;
  double ec = 1.0e36;
  double alfad = 1.0e36;
  double ed = 1.0e36;
  double crit1 = 1.0e36;
  double crit2 = 1.0e36;
  // output.F:491-495. p0 is in hPa (mb), p0_model in ubar, grav in cm/s^2.
  double p0 = 0;
  double p0_model = 0;
  double grav = 0;
};

// Call before enddef: defines time/year/day/iter/ut/timestep.
[[nodiscard]] std::string DefineHistoryClock(int ncid, int time_dim,
                                             const HistoryNotes& notes);

// Call once per frame after enddef, on rank 0 only.
[[nodiscard]] std::string WriteHistoryClock(int ncid, std::size_t record,
                                            ModelTime when,
                                            const HistoryNotes& notes);

// Lower boundaries written to both primary and secondary histories. All six
// pointers must be non-null together. gzigm1/gzigm2/gnsrhs are geographic fields
// from mag2geo_2d (nchist.F deflbc/wrlbc); defined only when all three are
// non-null, otherwise omitted so legacy test headers stay unchanged.
struct LowerBoundaries {
  const Surface* tlbc = nullptr;
  const Surface* ulbc = nullptr;
  const Surface* vlbc = nullptr;
  const Surface* tlbc_nm = nullptr;
  const Surface* ulbc_nm = nullptr;
  const Surface* vlbc_nm = nullptr;
  const Surface* gzigm1 = nullptr;
  const Surface* gzigm2 = nullptr;
  const Surface* gnsrhs = nullptr;
};

// Call before enddef. lbc_ids has 6 slots and is untouched when lower is null.
// sech_nbyte applies only to secondary history (deflbc secondary branch,
// nchist.F:2388-2396): when 8, the six LBC surfaces and three gzigm surfaces
// are defined as double. Primary history callers pass the default 4, keeping
// the existing float behavior.
[[nodiscard]] std::string DefineFixedHistory(int ncid, const Grid& grid,
                                             const char* history_type,
                                             const HistoryNotes& notes,
                                             const LowerBoundaries* lower,
                                             int lbc_ids[6],
                                             int sech_nbyte = 4);

// Rank 0 only, after enddef: writes magnetic coordinates, LBC scalars, and rank 0's own lower-boundary strips.
[[nodiscard]] std::string WriteFixedHistory(int ncid, const Grid& grid,
                                            const Domain& domain,
                                            const LowerBoundaries* lower,
                                            const int lbc_ids[6],
                                            std::size_t record);

// Look up the six already-defined lower-boundary variables when appending.
[[nodiscard]] std::string LookupLowerBoundaries(int ncid, int lbc_ids[6]);

// Must be called by all ranks. Returns immediately if lower is null. Rank 0
// receives strips from other ranks and writes them. When sech_nbyte=8, packs
// as double + MPI_DOUBLE + nc_put_vara_double (matching the double definition
// in DefineFixedHistory above); default 4 preserves float behavior. Primary
// history callers pass 8 (primary LBCs are always double regardless of sech_nbyte).
[[nodiscard]] std::string ExchangeLowerBoundaries(
    int ncid, int rank, int size, int ntask_lon, int ntask_lat,
    const Grid& grid, const Domain& domain, const LowerBoundaries* lower,
    const int lbc_ids[6], std::size_t record, int sech_nbyte = 4);

}  // namespace tiegcm

#endif  // TIEGCM_IO_HISTORY_META_H_
