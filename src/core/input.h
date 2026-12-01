#ifndef TIEGCM_CORE_INPUT_H_
#define TIEGCM_CORE_INPUT_H_

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "grid.h"
#include "model_time.h"

namespace tiegcm {

struct Calendar {
  int start_year = 0;
  int start_day = 0;
  int advance = 0;
};

struct SourceSpec {
  std::filesystem::path file;
  ModelTime start;
};

struct HistoryWindow {
  ModelTime start;
  ModelTime stop;
  ModelTime interval;
};

struct HistorySpec {
  // Sequence of time windows (>=1; [0] is the first window). Fortran's
  // PRISTART/PRISTOP/PRIHIST allow multiple series (mxseries=10, secondary 50);
  // in JSON, start/stop/interval can each be a single [day,hr,min,sec] or an
  // array of 4-tuples, and all three must have the same count. Single-series
  // form is byte-for-byte equivalent to the original format.
  std::vector<HistoryWindow> series;
  std::filesystem::path output;
  int max_histories = 0;
  std::vector<std::string> fields;
  // Byte width of secondary history variables (Fortran sech_nbyte,
  // input.F:1536 defaults to 4, only 4 or 8 allowed). Ignored for primary
  // (primary history is always double).
  int sech_nbyte = 4;
};

struct BoundaryFiles {
  std::filesystem::path gswm_mi_di;
  std::filesystem::path gswm_mi_sdi;
  std::filesystem::path gswm_nm_di;
  std::filesystem::path gswm_nm_sdi;
  // These three are mutually exclusive with GSWM. SABER and TIDI may be given
  // together; CTMT is given alone.
  std::filesystem::path saber_ncfile;
  std::filesystem::path tidi_ncfile;
  std::filesystem::path ctmt_ncfile;
  // Background lower boundary (bgrd_data.F): SABER/WINDII-HRDI T/U/V/Z, 2.5 deg
  // grid only. Compatible with both the three above and GSWM -- it replaces the
  // background rather than adding perturbations.
  std::filesystem::path bgrddata_ncfile;
};

// One entry for advance.F set_index: day, hour, minute, second, value.
struct IndexSample {
  int day = 0;
  int hour = 0;
  int minute = 0;
  int second = 0;
  double value = 0;
};

struct ForcingSpec {
  std::string potential_model;
  double power = 0;
  bool power_set = false;
  double ctpoten = 0;
  double f107 = 0;
  double f107a = 0;
  bool f107_set = false;
  bool f107a_set = false;
  bool ctpoten_set = false;
  std::filesystem::path he_coefs;
  // Constant IMF / solar wind for Weimer 2005. Keys are optional. Under WEIMER,
  // each parameter must be set via its constant, its *_time series, or
  // imf_ncfile. wei05sc is optional; defaults to data/wei05sc.nc when omitted.
  double bx_imf = 0;
  double by_imf = 0;
  double bz_imf = 0;
  double swvel = 0;
  double swden = 0;
  bool bx_imf_set = false;
  bool by_imf_set = false;
  bool bz_imf_set = false;
  bool swvel_set = false;
  bool swden_set = false;
  std::vector<IndexSample> bx_imf_time;
  std::vector<IndexSample> by_imf_time;
  std::vector<IndexSample> bz_imf_time;
  std::vector<IndexSample> swvel_time;
  std::vector<IndexSample> swden_time;
  // input.F *_time arrays, overriding the corresponding constants. kp_time
  // recomputes power/ctpoten via hp_from_kp/ctpoten_from_kp (matching
  // advance.F:292-302).
  std::vector<IndexSample> power_time;
  std::vector<IndexSample> ctpoten_time;
  std::vector<IndexSample> kp_time;
  std::vector<IndexSample> f107_time;
  std::vector<IndexSample> f107a_time;
  // AL index has no physics consumer; recorded to history only.
  double al = 1.0e36;
  bool al_set = false;
  std::vector<IndexSample> al_time;
  // Joule heating multiplier (qjoule.F:137-139). Namelist default 1.5
  // (input.F:623-626).
  double joulefac = 1.5;
  // When indices_interp=0, time series hold the left endpoint instead of linear
  // interpolation. Default true.
  bool indices_interp = true;
  std::filesystem::path wei05sc;
  std::filesystem::path imf_ncfile;
  // Empty disables GPI. When non-empty, unset f107/f107a/power/ctpoten are
  // filled each step by getgpi.
  std::filesystem::path gpi_ncfile;
  // Empty selects EUVAC (ssflux). When non-empty, solar flux is interpolated
  // per step from this file via get_soldata (qrj.F init_sflux else branch),
  // without multiplying by sfeps.
  std::filesystem::path see_ncfile;
  // Either being non-empty switches potential_model to AMIE (input.F:759-764).
  // amie_ibkg defaults to 0.
  std::filesystem::path amienh;
  std::filesystem::path amiesh;
  int amie_ibkg = 0;
  // 1e36 when omitted (input.F spval). In that case SAPS uses fkp from GPI, or
  // module initial value 0 if no GPI file is given.
  double kp = 1.0e36;
  bool kp_set = false;
};

// Physics process switches, matching namelist DYNAMO/AURORA/CALC_HELIUM/
// CURRENT_PG/CURRENT_KQ. Defaults follow input.F: dynamo=1 (738-739),
// aurora=1 (532-534), calc_helium=1 (699-701), current_pg=1 (305),
// current_kq=0 (306). The sixth fallback switch POTENTIAL_MODEL stays under
// forcing -- it selects an external high-latitude potential model rather than a
// process switch.
// The physics section is optional (uses the defaults above); if present, all
// five keys are required.
// eclipse / eclipse_list are optional: doEclipse defaults to .false.
// (input.F:324), and an empty path defaults to data/eclipse_list.nc.
struct PhysicsSpec {
  bool dynamo = true;
  bool aurora = true;
  bool calc_helium = true;
  bool current_pg = true;
  bool current_kq = false;
  bool eclipse = false;
  std::filesystem::path eclipse_list;
  // SAPS, solar protons, high-energy electrons, cion. All off by default (input.F).
  bool saps = false;
  std::filesystem::path subaur_data;
  bool add_sproton = false;
  bool add_helectron = false;
  bool use_cion = false;
  // #ifdef GAMERA. Off by default; not used in the one-day case. When on,
  // gamera_ncfile provides the two buffers received from REMIX (gvar/avar)
  // instead of empirical aurora.
  bool gamera = false;
  std::filesystem::path gamera_ncfile;
  // When oneway is true, skip those two buffers and read MIX netCDF4 groups
  // instead (mage_oneway.F). Off by default (input.F:325). Requires gamera=true
  // and a non-empty mixfile.
  bool oneway = false;
  std::filesystem::path mixfile;
  // Upper-level N2 log extrapolation (comp.F:990-1015): where O2+O+He~=1,
  // scale N2 by number density instead of mass mixing ratio. Off by default
  // (input.F:321).
  bool enforce_n2 = false;
};

// nudge.F90. Entire section is optional. Once files are specified, omitted
// relaxation parameters default per inp_lbc: sponge=0, delta/power=1, alpha=0.
// Omitting lbc/f4d disables nudging for that field without reading files.
struct NudgeFieldSpec {
  std::string name;
  bool lbc = false;
  bool volume = false;
};

struct NudgeSpec {
  std::string prefix;
  std::vector<std::filesystem::path> files;
  std::string postfix;
  std::vector<NudgeFieldSpec> fields;
  bool use_refdate = false;
  int ref_year = 0;
  int ref_doy = 0;
  // The three fields below do not come from nudge keys; filled from calendar
  // and grid when opening files.
  int start_year = 0;
  int start_day = 0;
  double zibot = -7;
  double sponge_deg = 0;
  double sponge_lev = 0;
  double delta_deg = 1;
  double delta_lev = 1;
  double power_h = 1;
  double power_v = 1;
  double alpha = 0;
};

struct MpiSpec {
  int ntask_lat = 0;
  int ntask_lon = 0;
};

// Ionosphere numerical parameters matching namelist COLFAC/OPDIFFCAP/
// OPDIFFRATE/OPDIFFLEV/OPFLOOR/OPRATE/OPLEV/OPLATWIDTH. Both the section and
// individual keys are optional, defaulting per input.F:618-683 where all
// cap/floor branches are disabled: cap/floor amplitudes default to 0, and
// transition altitudes use std::nullopt as the unset sentinel (spval in Fortran).
// The reference run sets none of these, taking the disabled branch; the
// enabled branch is covered by closed-form unit tests.
//
// COLFAC is the O+~O resonant collision factor shared by lamdas
// (conductivity.F) and oplus (oplus.F:371); stored once here and read by both.
struct IonosphereSpec {
  double colfac = 1.5;
  // Altitude-dependent cap on ambipolar diffusion:
  // dj <= cap/(1+exp(rate*(z-lev))). Branch skipped if any of the three is
  // unset or zero (cap=0, rate=0, or lev absent; oplus.F:391-402).
  double opdiffcap = 0;
  double opdiffrate = 0;
  std::optional<double> opdifflev;
  // Smooth O+ density floor:
  // opfloor*exp(-(rlatm/rtd/latwidth)^2)/(1+exp(-rate*(z-lev))).
  // Disabled if any of the four keys is zero or unset (oplus.F:1024-1037).
  double opfloor = 0;
  double oprate = 0;
  std::optional<double> oplev;
  double oplatwidth = 0;
  // Four electron/ion temperature parameters for settei.F, all using input.F
  // defaults: et=.false. (322), electron_heating=6 (684, Smithtro & Solomon
  // 2008 6th-order formula; only 4 or 6 allowed), te_cap=ti_cap=10000
  // (318-319). None are set in the reference run, so the default branch runs.
  bool et = false;
  int electron_heating = 6;
  double te_cap = 10000.0;
  double ti_cap = 10000.0;
};

// Geomagnetic input. igrf_coeffs points to an IAGA V-MOD format IGRF text
// file; if omitted, the hardcoded table in apex.F90 is used (matching Fortran).
struct MagneticSpec {
  std::filesystem::path igrf_coeffs;
};

// JSON input for the one-day run. Load rejects missing keys, type errors, and
// unrecognized keys.
struct Input {
  std::string label;
  Calendar calendar;
  Grid grid;
  int step_seconds = 0;
  int nstep_sub = 0;
  std::int64_t nstep = 0;
  // input.F tide(10)/tide2(2): semidiurnal and diurnal tide amplitudes/phases.
  // Hough lower boundary is in forcing/hough.h; zero values only affect
  // dtide/sdtide in history output.
  std::array<double, 10> tide{};
  std::array<double, 2> tide2{};
  // input.F tide3m3(2): 2-day wave amplitude/phase. Fortran immediately calls
  // shutdown if either component > 0 (input.F:521-523), so the feature never
  // existed; C++ rejects it identically while allowing omitted/zero values.
  std::array<double, 2> tide3m3{};
  // input.F eddy_dif: 0/1 switch. >0 uses DOY-dependent eddy diffusion
  // (cons.F:188-235), otherwise constant profile. Default 0 (input.F:750-753,
  // ispval/<=0 -> 0).
  int eddy_dif = 0;
  // input.F duff: whether N(2D)+O2->NO+O uses Duff et al. (2003) or constant
  // 5.0e-12 (chemrates.F:261). Default false (input.F:326).
  bool duff = false;
  SourceSpec source;
  HistorySpec primary;
  HistorySpec secondary;
  BoundaryFiles boundary;
  ForcingSpec forcing;
  PhysicsSpec physics;
  IonosphereSpec ionosphere;
  std::optional<MagneticSpec> magnetic;
  std::optional<MpiSpec> mpi;
  std::optional<NudgeSpec> nudge;
  // hpss_path: HPSS archive directory (input.F:43/203/271; empty = no dispose
  // script). When non-empty, rank 0 creates dispose_<pid>.hsi and appends
  // hsi put + annotate after each history volume is written.
  std::string hpss_path;
  std::vector<std::string> warnings;

  static std::expected<Input, std::string> Load(
      const std::filesystem::path& path);
};

}  // namespace tiegcm

#endif  // TIEGCM_CORE_INPUT_H_
