#include "neutral_step.h"

#include <cmath>
#include <numbers>
#include <vector>

#include "addiag.h"
#include "calendar.h"
#include "chapman.h"
#include "chemrates.h"
#include "cpktkm.h"
#include "diag_halo.h"
#include "eclipse.h"
#include "global_filter.h"
#include "halo.h"
#include "hdif.h"
#include "newton.h"
#include "phase_timing.h"
#include "qinite.h"
#include "qrj.h"
#include "see.h"
#include "solar_spectrum.h"
#include "swdot.h"
#include "temperature.h"

namespace tiegcm {

static_assert(SeeTable::kBins == SolarSpectrum::kBins,
              "SEE 波段数必须等于 qrj.F 的 lmax=37");

// Phase timing for PrepareNeutralTemperature (TIEGCM_PHASE_TIMING=1). In np16
// [dyn] this block is reported as `prep`, taking ~1/3 of a step, and consists
// of seven per-latitude kernels plus three halo exchanges; breaking it into
// sub-phases shows which part to optimize.
PhaseProbe g_prep_neutral_probe("neutral",
                                {"halo1", "addiag", "halo2", "swdot", "chapman",
                                 "chemrates", "solar", "qinite", "cpktkm",
                                 "newton", "newtono", "n2halo", "hdif1",
                                 "hdif2", "hdif3"});

std::expected<void, std::string> PrepareNeutralTemperature(
    const DerivedConstants& constants, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, int year, int day, double seconds,
    double f107, double f107a, State* state, ThermalWorkspace* work,
    EclipseCatalog* eclipse, const SeeTable* see, bool duff) {
  const int time_level = state->itp;
  const int output_level = state->itc;
  const int lev0 = 1;
  const int lev1 = grid.Nlevp1();
  const int lon0 = domain.Lon0();
  const int lon1 = domain.Lon1();
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const double sfeps = DerivedConstants::SolarDistanceFactor(day);

  g_prep_neutral_probe.Restart();
  if (!state->itp_halos_valid) {
    if (auto halo = FillHalos(grid, domain, ntask_lon, ntask_lat, state);
        !halo) {
      return std::unexpected(halo.error());
    }
  }
  g_prep_neutral_probe.Mark(0);
  AddDiagnostics(constants, grid, time_level, lon0, lon1, lat0, lat1, state,
                 work);
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = lev0; k <= lev1; ++k) {
        state->z(k, i, j, output_level) = state->z(k, i, j, time_level);
      }
    }
  }
  g_prep_neutral_probe.Mark(1);
  // The previous FillHalos already populated all fields. AddDiagnostics only
  // modifies these eight (plus n2, which is not in this list and exchanged
  // separately below), so refresh only their halos here.
  if (auto halo =
          FillHalos(grid, domain, ntask_lon, ntask_lat, state,
                    {&state->vc, &state->mbar, &state->xnmbar, &state->barm,
                     &state->xnmbari, &state->scht, &state->schti, &state->z});
      !halo) {
    return std::unexpected(halo.error());
  }
  g_prep_neutral_probe.Mark(2);

  // Hoist the n2 halo and hdif1/hdif2 (which do not depend on swdot/solar)
  // before the load-imbalanced region to avoid 3 halo synchronization barriers
  // caused by day/night solar load differences; hdif3 depends on cpktkm and
  // stays after the loop.
  ExchangePoleAndHalo3d(grid, domain, ntask_lon, ntask_lat, {&state->n2});
  g_prep_neutral_probe.Mark(11);
  DiffusionCoefficients(constants, *state, time_level, lev0, lev1, lon0, lon1,
                        lat0, lat1, work);
  ExchangeHalo3d(grid, domain, ntask_lon, ntask_lat, {&work->fkmh});
  g_prep_neutral_probe.Mark(12);
  DiffusionTerms(constants, *state, time_level, lev0, lev1, lon0, lon1, lat0,
                 lat1, work);
  ExchangeHalo3d(grid, domain, ntask_lon, ntask_lat,
                 {&work->kldt, &work->kldu, &work->kldv, &work->kldo2,
                  &work->kldo1, &work->kldhe});
  g_prep_neutral_probe.Mark(13);

  const GlobalRingFilter ring_filter =
      MakeGlobalRingFilter(constants, grid, domain, ntask_lon);
  VerticalVelocity(constants, grid, *state, time_level, output_level, lev0,
                   lev1, lon0, lon1, lat0, lat1, ring_filter, state);

  g_prep_neutral_probe.Mark(3);
  SolarSpectrum spectrum = MakeSolarSpectrum(f107, f107a, sfeps);
  if (see != nullptr) {
    auto sampled = SampleSee(*see, year, day, static_cast<int>(seconds));
    if (!sampled) return std::unexpected(sampled.error());
    spectrum = MakeSolarSpectrum(*sampled);
  }
  if (eclipse != nullptr) {
    int month = 0;
    int day_of_month = 0;
    MonthDay(year, day, &month, &day_of_month);
    eclipse->Select(year, month, day_of_month);
  }
  for (int lat = lat0; lat <= lat1; ++lat) {
    Chapman(constants, grid, *state, time_level, day, seconds, lev0, lev1, lon0,
            lon1, lat, work);
    g_prep_neutral_probe.Mark(4);
    ChemRatesTdep(*state, time_level, lev0, lev1, lon0, lon1, lat, f107, sfeps,
                  duff, work);
    g_prep_neutral_probe.Mark(5);
    std::vector<double> eclipse_factor;
    const double* eclipse_at = nullptr;
    if (eclipse != nullptr) {
      eclipse_factor.assign(static_cast<std::size_t>(lon1 + 1), 1.0);
      constexpr double kReKm = 6.37122e8 * 1e-5;
      constexpr double kHeightKm = 300.0;
      const double sza =
          std::numbers::pi - std::asin(kReKm / (kReKm + kHeightKm));
      const double ut = seconds / 3600.0;
      const int nlon = grid.Nlon();
      for (int i = lon0; i <= lon1; ++i) {
        if (work->chi(i, lat) > sza) continue;
        int ishift = i - 2;
        if (ishift <= 0) ishift += nlon;
        if (ishift >= nlon + 1) ishift -= nlon;
        const double longitude = grid.Glon(ishift);
        const double slt_raw = ut + longitude / 15.0;
        const double slt_wrapped = std::fmod(slt_raw, 24.0);
        const double slt = slt_wrapped < 0 ? slt_wrapped + 24.0 : slt_wrapped;
        const EclipseMask mask =
            eclipse->Mask(grid.Glat(lat), longitude, kHeightKm, ut, slt);
        eclipse_factor[static_cast<std::size_t>(i)] = mask.factor;
      }
      eclipse_at = eclipse_factor.data();
    }
    SolarHeating(constants, spectrum, *state, time_level, lev0, lev1, lon0,
                 lon1, lat, f107, sfeps, work, eclipse_at);
    g_prep_neutral_probe.Mark(6);
    Qinite(constants, *state, time_level, lev0, lev1, lon0, lon1, lat, work);
    g_prep_neutral_probe.Mark(7);
    SpecificHeat(constants, *state, time_level, lev0, lev1, lon0, lon1, lat,
                 work);
    g_prep_neutral_probe.Mark(8);
    NewtonCooling(constants, grid, *state, time_level, year, day, seconds, lev0,
                  lev1, lon0, lon1, lat, work);
    g_prep_neutral_probe.Mark(9);
    NewtonAtomicOxygen(constants, grid, *state, time_level, lev0, lev1, lon0,
                       lon1, lat, work);
    g_prep_neutral_probe.Mark(10);
  }

  DiffusionFluxes(constants, lev0, lev1, lon0, lon1, lat0, lat1, work);
  g_prep_neutral_probe.Mark(14);
  g_prep_neutral_probe.Finish();
  return {};
}

std::expected<TemperatureStep, std::string> AdvanceNeutralTemperature(
    const DerivedConstants& constants, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, int year, int day, double seconds,
    double f107, double f107a, State* state, ThermalWorkspace* work,
    const SeeTable* see, bool duff) {
  if (auto prep = PrepareNeutralTemperature(
          constants, grid, domain, ntask_lon, ntask_lat, year, day, seconds,
          f107, f107a, state, work, nullptr, see, duff);
      !prep) {
    return std::unexpected(prep.error());
  }
  // filter_tn in dt and filter_w in swdot share the same full-circle longitude
  // gather; rebind the callback here (MakeGlobalRingFilter only captures
  // references at negligible cost).
  const GlobalRingFilter ring_filter =
      MakeGlobalRingFilter(constants, grid, domain, ntask_lon);
  TemperatureStep step;
  step.max_relative_residual = AdvanceTemperature(
      constants, *state, state->itp, state->itc, 1, grid.Nlevp1(),
      domain.Lon0(), domain.Lon1(), domain.Lat0(), domain.Lat1(), grid.Nlonp4(),
      day, work, state, ring_filter);
  return step;
}

}  // namespace tiegcm
