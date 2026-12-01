#ifndef TIEGCM_COMPOSITION_NEUTRAL_STEP_H_
#define TIEGCM_COMPOSITION_NEUTRAL_STEP_H_

#include <expected>
#include <string>

#include "constants.h"
#include "domain.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

class EclipseCatalog;
struct SeeTable;

struct TemperatureStep {
  double max_relative_residual = 0;
};

// All preparation before dt: halo filling, diagnostics, swdot,
// chapman/chemrates/qrj/qinite, specific heat, Newton cooling, halo exchange for
// n2 and diffusion coefficients, and hdif1/hdif2/hdif3. Afterward,
// cp/kt/km/cool_*/hdt/kld*/qtotal (the qrj+qinite portion) in work are ready,
// but the tridiagonal system in dt is **not** solved.
//
// Split out so the driver can insert qjion/qjoule_ti/settei before dt—they
// accumulate ion-chemistry and electron-collision heating onto work->qtotal,
// and dt consumes that accumulated qtotal (dynamics.F order: qjion 666 ->
// qjoule_ti 692 -> settei 715 -> dt 857).
// When eclipse is non-null, calculate_ecf.F provides an obscuration factor per
// longitude to multiply into solar heating; nullptr leaves the qrj expression
// unchanged.
// When see is non-null, the step's spectrum is interpolated from the SEE table
// (the else branch of qrj.F init_sflux) instead of EUVAC; nullptr keeps the old
// behavior.
std::expected<void, std::string> PrepareNeutralTemperature(
    const DerivedConstants& constants, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, int year, int day, double seconds,
    double f107, double f107a, State* state, ThermalWorkspace* work,
    EclipseCatalog* eclipse = nullptr, const SeeTable* see = nullptr,
    bool duff = false);

// Advance neutral temperature once on this process's subdomain. Solar heating
// is written into qtotal via Chapman slant columns and qrj. qji_tn is still
// supplied by the caller because ion velocities and lam1 do not yet include
// magnetic and electric fields.
// Both halo exchanges between the three horizontal diffusion steps and the
// full-circle longitude gathers required by swdot's filter_w and dt's filter_tn
// are handled here (the dynamics layer does not touch MPI), so multi-rank and
// single-rank runs yield the same solution (measured global-sum relative
// difference between np=1 and np=16 is 3e-14, due to reduction order rather
// than physics).
//
// Equivalent to PrepareNeutralTemperature followed immediately by dt
// (AdvanceTemperature). Paths that advance only temperature without running
// oplus/elden/settei (bench_step, check_temperature, test_temperature) use this
// combined entry point; a full dynamics step uses Prepare + explicit dt.
std::expected<TemperatureStep, std::string> AdvanceNeutralTemperature(
    const DerivedConstants& constants, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, int year, int day, double seconds,
    double f107, double f107a, State* state, ThermalWorkspace* work,
    const SeeTable* see = nullptr, bool duff = false);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_NEUTRAL_STEP_H_
