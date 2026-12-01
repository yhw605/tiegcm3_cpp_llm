#include "run_model.h"

#include <mpi.h>

#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

#include "amie.h"
#include "apex.h"
#include "aurora.h"
#include "bgrddata.h"
#include "calendar.h"
#include "climatology.h"
#include "comp_ar.h"
#include "comp_o2o.h"
#include "constants.h"
#include "domain.h"
#include "dispose.h"
#include "dynamics_step.h"
#include "dynamo_driver.h"
#include "eclipse.h"
#include "gpi.h"
#include "gswm.h"
#include "halo.h"
#include "helium.h"
#include "high_lat_potential.h"
#include "history.h"
#include "hough.h"
#include "imf.h"
#include "laplacian.h"
#include "local_comm.h"
#include "loop.h"
#include "mag_geometry.h"
#include "mag_grid.h"
#include "mage_handshake.h"
#include "hidra.h"
#include "mage_import.h"
#include "mage_oneway.h"
#include "magfield.h"
#include "major_species.h"
#include "minor_species.h"
#include "nudge.h"
#include "oplus.h"
#include "primary.h"
#include "saps.h"
#include "secondary.h"
#include "see.h"
#include "source.h"
#include "state.h"
#include "temperature_step.h"
#include "workspace.h"

namespace tiegcm {
namespace {

Field<4>* Prognostic(State* state, std::string_view name) {
  if (name == "TN") return &state->tn;
  if (name == "UN") return &state->un;
  if (name == "VN") return &state->vn;
  if (name == "O2") return &state->o2;
  if (name == "O1") return &state->o1;
  if (name == "HE") return &state->he;
  if (name == "OP") return &state->op;
  if (name == "N2D") return &state->n2d;
  if (name == "N4S") return &state->n4s;
  if (name == "NO") return &state->no;
  if (name == "AR") return &state->ar;
  if (name == "TI") return &state->ti;
  if (name == "TE") return &state->te;
  if (name == "NE") return &state->ne;
  if (name == "OMEGA") return &state->omega;
  if (name == "O2P") return &state->o2p;
  if (name == "Z") return &state->z;
  if (name == "POTEN") return &state->poten;
  if (name == "TN_NM") return &state->tn_nm;
  if (name == "UN_NM") return &state->un_nm;
  if (name == "VN_NM") return &state->vn_nm;
  if (name == "O2_NM") return &state->o2_nm;
  if (name == "O1_NM") return &state->o1_nm;
  if (name == "HE_NM") return &state->he_nm;
  if (name == "OP_NM") return &state->op_nm;
  if (name == "N2D_NM") return &state->n2d_nm;
  if (name == "N4S_NM") return &state->n4s_nm;
  if (name == "NO_NM") return &state->no_nm;
  if (name == "AR_NM") return &state->ar_nm;
  if (name == "MBAR") return &state->mbar;
  if (name == "BARM") return &state->barm;
  if (name == "XNMBAR") return &state->xnmbar;
  if (name == "XNMBARI") return &state->xnmbari;
  if (name == "SCHT") return &state->scht;
  if (name == "SCHTI") return &state->schti;
  if (name == "VC") return &state->vc;
  return nullptr;
}

void BlendNudgeLower(NudgeSession& session, ThermalWorkspace* work, int lon0,
                     int lon1, int lat0, int lat1) {
  if (work == nullptr) return;
  for (const NudgeFieldSpec& field : session.Fields()) {
    if (!field.lbc) continue;
    Surface* surface = nullptr;
    if (field.name == "TN") surface = &work->t_lbc;
    if (field.name == "UN") surface = &work->u_lbc;
    if (field.name == "VN") surface = &work->v_lbc;
    if (field.name == "Z") surface = &work->z_lbc;
    if (surface == nullptr) continue;
    for (int j = lat0; j <= lat1; ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        const NudgeSample sample =
            session.Lower(field.name, i, j, (*surface)(i, j));
        if (sample.applied) (*surface)(i, j) = sample.value;
      }
    }
  }
}

void BlendNudgeVolume(NudgeSession& session, State* state, int lon0, int lon1,
                      int lat0, int lat1) {
  if (state == nullptr) return;
  const int itc = state->itc;
  for (const NudgeFieldSpec& field : session.Fields()) {
    if (!field.volume) continue;
    Field<4>* values = Prognostic(state, field.name);
    if (values == nullptr) continue;
    for (int k = 1; k <= session.MaxLevel(); ++k) {
      for (int j = lat0; j <= lat1; ++j) {
        for (int i = lon0; i <= lon1; ++i) {
          const NudgeSample sample =
              session.Volume(field.name, k, i, j, (*values)(k, i, j, itc));
          if (sample.applied) (*values)(k, i, j, itc) = sample.value;
        }
      }
    }
  }
}

// The 29 primary history field names, ordered as the first nf4d_hist=29 entries
// of f4d starting at fields.F:225 (fields.F:21). Fortran primary history does
// not parse a name list and simply writes these 29; C++ WritePrimaryFrame
// needs an explicit list, so it is defined in this single place.
const std::vector<std::string>& PrimaryHistoryNames() {
  static const std::vector<std::string> names = {
      "TN",    "UN",     "VN",     "O2",    "O1",    "HE",    "OP",    "N2D",
      "N4S",   "NO",     "AR",     "TI",    "TE",    "NE",    "OMEGA", "O2P",
      "Z",     "POTEN",  "TN_NM",  "UN_NM", "VN_NM", "O2_NM", "O1_NM", "HE_NM",
      "OP_NM", "N2D_NM", "N4S_NM", "NO_NM", "AR_NM"};
  return names;
}

std::string UpperCopy(std::string s) {
  for (char& ch : s) {
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  }
  return s;
}

// Same convention as test/bench: paths relative to the repo root resolve from
// the current directory first, falling back to $TIEGCM_DATA (or
// ~/data/TIEGCM-Data) with any leading "data/" prefix stripped.
std::expected<std::filesystem::path, std::string> ResolveDataPath(
    const std::filesystem::path& configured) {
  if (std::filesystem::exists(configured)) {
    return configured;
  }
  const char* env = std::getenv("TIEGCM_DATA");
  const std::filesystem::path root =
      (env != nullptr && env[0] != '\0')
          ? std::filesystem::path(env)
          : std::filesystem::path(
                std::getenv("HOME") != nullptr ? std::getenv("HOME") : "") /
                "data" / "TIEGCM-Data";
  std::filesystem::path tail;
  bool dropped = false;
  for (const auto& part : configured) {
    if (!dropped && part == "data") {
      dropped = true;
      continue;
    }
    tail /= part;
  }
  const std::filesystem::path resolved = root / tail;
  if (!std::filesystem::exists(resolved)) {
    return std::unexpected("找不到强迫文件 " + configured.string() + "（已试 " +
                           resolved.string() + "）");
  }
  return resolved;
}

std::expected<std::vector<GswmClimatology>, std::string> LoadGswmFiles(
    const Input& input) {
  std::vector<GswmClimatology> tides;
  for (const std::filesystem::path& path :
       {input.boundary.gswm_mi_di, input.boundary.gswm_mi_sdi,
        input.boundary.gswm_nm_di, input.boundary.gswm_nm_sdi}) {
    // Empty path = component absent (mi falls back to Hough, nm is skipped), matching len_trim>0.
    if (path.empty()) continue;
    auto resolved = ResolveDataPath(path);
    if (!resolved) {
      return std::unexpected(resolved.error());
    }
    auto clim = LoadGswm(*resolved, input.grid.Nlon(), input.grid.Nlat());
    if (!clim) {
      return std::unexpected(clim.error());
    }
    tides.push_back(std::move(*clim));
  }
  return tides;
}

std::vector<TimedValue> ToTimed(const std::vector<IndexSample>& series) {
  std::vector<TimedValue> out;
  out.reserve(series.size());
  for (const IndexSample& sample : series) {
    out.push_back(TimedValue{static_cast<std::int64_t>(sample.day) * 86400 +
                                 static_cast<std::int64_t>(sample.hour) * 3600 +
                                 static_cast<std::int64_t>(sample.minute) * 60 +
                                 sample.second,
                             sample.value});
  }
  return out;
}

}  // namespace

std::expected<RunSummary, std::string> RunModel(const Input& input) {
  int rank = 0;
  int size = 1;
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized) {
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
  }
  // When launched together with REMIX/HIDRA, split by app ID first so neither
  // decomposition nor halos include peers. Pure TIEGCM runs get ranks identical
  // to world ranks and keep using the original communicator.
  // Triggered when gamera+!oneway (looking for REMIX), or world size exceeds
  // decomposition size (MPMD with peers such as mock HIDRA). Pure jobs have
  // world == decomposition and skip split/join with unchanged behavior.
  std::optional<RemixLink> remix_link;
  bool remix_live = false;
  // Three HIDRA peers (40/54/59): rank/comm/id are identical across all ranks
  // (rank 0 broadcasts discovery results) for per-step ExportHidra gather (all
  // ranks) + send (rank 0 only).
  std::array<int, 3> hidra_ranks{-1, -1, -1};
  std::array<MPI_Comm, 3> hidra_comms{MPI_COMM_NULL, MPI_COMM_NULL,
                                      MPI_COMM_NULL};
  std::array<int, 3> hidra_ids{0, 0, 0};
  bool hidra_live = false;
  std::vector<double> export_zigm1;
  std::vector<double> export_zigm2;
  int ntask_lon = 1;
  int ntask_lat = 1;
  if (size != 1) {
    if (!input.mpi.has_value()) {
      return std::unexpected("多进程运行需要 mpi.ntask_lon/ntask_lat");
    }
    ntask_lon = input.mpi->ntask_lon;
    ntask_lat = input.mpi->ntask_lat;
    if (ntask_lon <= 0 || ntask_lat <= 0) {
      return std::unexpected("mpi.ntask_lon * mpi.ntask_lat 必须等于进程数");
    }
  }
  const bool mpmd_peers =
      initialized && size != 1 && ntask_lon * ntask_lat != size;
  if (initialized &&
      ((input.physics.gamera && !input.physics.oneway) || mpmd_peers)) {
    const int world_size = size;
    auto model = SplitModel(MPI_COMM_WORLD, kTiegcmAppId);
    if (!model) return std::unexpected(model.error());
    if (model->size != world_size) {
      SetModelComm(model->comm);
      rank = model->rank;
      size = model->size;
    } else if (model->comm != MPI_COMM_NULL) {
      MPI_Comm_free(&model->comm);
    }
    auto joined = JoinRemix(MPI_COMM_WORLD, rank, kTiegcmAppId);
    if (!joined) return std::unexpected(joined.error());
    int live = joined->remix_rank >= 0 ? 1 : 0;
    MPI_Bcast(&live, 1, MPI_INT, 0, ModelComm());
    remix_live = live == 1;
    remix_link = std::move(*joined);
    // The HIDRA peer table must be identical across all ranks: only the cpl
    // member (rank 0) has the IAm table while other ranks have an empty link
    // (all hidra -1); using it directly would diverge (rank 0 enters gather
    // while others skip -> Gatherv hangs forever). Rank 0 broadcasts discovery.
    // hidra_ids uses the same order as ExportHidra (40/54/59).
    for (int h = 0; h < 3; ++h) {
      hidra_ranks[h] = -1;
      hidra_comms[h] = MPI_COMM_NULL;
    }
    if (rank == 0 && remix_link && remix_link->remix != MPI_COMM_NULL) {
      const int ids[3] = {kTiegcmAppId + kHidraId, kTiegcmAppId + kHidraNId,
                          kTiegcmAppId + kHidraSId};
      const int found[3] = {remix_link->hidra_rank, remix_link->hidra_n_rank,
                            remix_link->hidra_s_rank};
      for (int h = 0; h < 3; ++h) {
        if (found[h] >= 0) {
          hidra_ranks[h] = found[h];
          hidra_comms[h] = remix_link->remix;
          hidra_ids[h] = ids[h];
        }
      }
    }
    MPI_Bcast(hidra_ranks.data(), 3, MPI_INT, 0, ModelComm());
    // comm is an MPI_Comm and cannot be Bcast directly; reconstructing handles
    // on non-zero ranks from peer presence is impractical, so sends happen only
    // on rank 0 (ExportHidra checks rank==0 && valid comm) while other ranks
    // pass NULL and only participate in gather. Same for hidra_ids (rank 0 only).
    hidra_live =
        hidra_ranks[0] >= 0 || hidra_ranks[1] >= 0 || hidra_ranks[2] >= 0;
  }

  if (size != 1) {
    if (ntask_lon * ntask_lat != size) {
      return std::unexpected("mpi.ntask_lon * mpi.ntask_lat 必须等于进程数");
    }
  }
  if (input.primary.series.front().start.Seconds() !=
      input.source.start.Seconds()) {
    return std::unexpected(
        "primary 第一组的 start 必须等于 source.start：状态只读进了源历史那一帧");
  }

  auto domain = Domain::Create(input.grid, ntask_lon, ntask_lat,
                               rank % ntask_lon, rank / ntask_lon);
  if (!domain) {
    return std::unexpected(domain.error());
  }
  const int lon0 = domain->Lon0();
  const int lon1 = domain->Lon1();
  const int lat0 = domain->Lat0();
  const int lat1 = domain->Lat1();

  State state(input.grid, lon0, lon1, lat0, lat1);
  ThermalWorkspace work(input.grid, lon0, lon1, lat0, lat1);
  const std::vector<double> argon_glbm = ArgonGlcmProfile(input.grid);
  auto read =
      ReadSource(input.source.file, input.source.start, input.physics,
                 input.grid, *domain, &state,
                 SourceBoundaries{&work.tlbc, &work.ulbc, &work.vlbc,
                                  &work.tlbc_nm, &work.ulbc_nm, &work.vlbc_nm},
                 argon_glbm);
  if (!read) {
    return std::unexpected(read.error());
  }

  // apxparm + magdyn once (tgcm.F:86-94/125). Degraded dynamo=0 config only
  // affects consdyn's dt1dts; derived quantities needed by lamdas are still computed.
  ApexCppBackend apex;
  if (input.magnetic.has_value() && !input.magnetic->igrf_coeffs.empty()) {
    auto loaded = apex.UseIgrfFile(input.magnetic->igrf_coeffs);
    if (!loaded) {
      return std::unexpected("无法加载 IGRF 系数：" + loaded.error());
    }
  }
  const MagneticGrid mgrid = MagneticGrid::FromGrid(input.grid);
  const double date =
      input.calendar.start_year + input.source.start.day / 366.0;
  auto geometry = SetupMagneticGeometry(date, input.grid, mgrid, apex,
                                        input.physics.dynamo ? 1 : 0);
  if (!geometry) {
    return std::unexpected(geometry.error());
  }
  const MagFieldDerived magnetic = DeriveMagField(*geometry);
  OplusMagnetic oplus_magnetic = SampleOplusMagnetic(input.grid, magnetic);

  OplusScratch oplus_scratch(input.grid, lon0, lon1, lat0, lat1);
  MinorSpeciesData minor_n2d(input.grid, lon0, lon1, lat0, lat1);
  MinorSpeciesData minor_n4s(input.grid, lon0, lon1, lat0, lat1);
  MinorSpeciesData minor_no(input.grid, lon0, lon1, lat0, lat1);
  MinorSpeciesData minor_ar(input.grid, lon0, lon1, lat0, lat1);
  MinorScratch minor_scratch(input.grid, lon0, lon1, lat0, lat1);
  MajorChemistry o2o_fs(input.grid, lon0, lon1, lat0, lat1);
  MajorSpeciesScratch major_scratch(input.grid, lon0, lon1, lat0, lat1);

  const bool use_climatology = !input.boundary.saber_ncfile.empty() ||
                               !input.boundary.tidi_ncfile.empty() ||
                               !input.boundary.ctmt_ncfile.empty();
  auto tides = use_climatology
                   ? std::expected<std::vector<GswmClimatology>, std::string>(
                         std::vector<GswmClimatology>{})
                   : LoadGswmFiles(input);
  if (!tides) {
    return std::unexpected(tides.error());
  }
  const auto load_window = [&](ModelTime* start, ModelTime* stop) {
    if (input.calendar.advance <= 0) {
      *start = ModelTime{input.calendar.start_day, 0, 0, 0};
      *stop = ModelTime{input.calendar.start_day + 1, 0, 0, 0};
      return;
    }
    // Time coverage of forcing fields spans the full run (start of first window
    // to stop of last window, including gaps between windows).
    *start = input.primary.series.front().start;
    *stop = input.primary.series.back().stop;
  };
  std::optional<SaberSeries> saber;
  std::optional<TidiSeries> tidi;
  std::optional<GswmClimatology> ctmt;
  if (!input.boundary.saber_ncfile.empty()) {
    auto path = ResolveDataPath(input.boundary.saber_ncfile);
    if (!path) {
      return std::unexpected(path.error());
    }
    ModelTime start;
    ModelTime stop;
    load_window(&start, &stop);
    auto loaded = SaberSeries::Load(*path, input.grid.Nlon(), input.grid.Nlat(),
                                    input.calendar.start_year, start, stop);
    if (!loaded) {
      return std::unexpected(loaded.error());
    }
    saber = std::move(*loaded);
  }
  if (!input.boundary.tidi_ncfile.empty()) {
    auto path = ResolveDataPath(input.boundary.tidi_ncfile);
    if (!path) {
      return std::unexpected(path.error());
    }
    ModelTime start;
    ModelTime stop;
    load_window(&start, &stop);
    auto loaded = TidiSeries::Load(*path, input.grid.Nlon(), input.grid.Nlat(),
                                   input.calendar.start_year, start, stop);
    if (!loaded) {
      return std::unexpected(loaded.error());
    }
    tidi = std::move(*loaded);
  }
  if (!input.boundary.ctmt_ncfile.empty()) {
    auto path = ResolveDataPath(input.boundary.ctmt_ncfile);
    if (!path) {
      return std::unexpected(path.error());
    }
    auto loaded = LoadGswm(*path, input.grid.Nlon(), input.grid.Nlat());
    if (!loaded) {
      return std::unexpected(loaded.error());
    }
    ctmt = std::move(*loaded);
  }

  // When eddy_dif>0, constants builds a daily eddy diffusivity table (cons.F:208-235); otherwise constant profile.
  const DerivedConstants constants(input.grid, input.step_seconds,
                                   input.eddy_dif);
  LowerBoundary boundary;
  // bgrddata background field: read once at init (rd_bgrddata), replacing constant background.
  std::optional<BgrdTable> bgrd;
  if (!input.boundary.bgrddata_ncfile.empty()) {
    auto path = ResolveDataPath(input.boundary.bgrddata_ncfile);
    if (!path) {
      return std::unexpected(path.error());
    }
    auto loaded = LoadBgrddata(*path, input.grid.Nlon(), input.grid.Nlat());
    if (!loaded) {
      return std::unexpected(loaded.error());
    }
    bgrd = std::move(*loaded);
  }
  // Corresponds to init_lbc: Hough profiles built once (bndry_diurnal/semidiurnal),
  // evaluating only complex exponentials per step. In SABER/TIDI/CTMT mode (goto 100),
  // even profile construction is skipped.
  HoughTides hough;
  if (!use_climatology) {
    HoughGrid hg;
    hg.nlat = input.grid.Nlat();
    hg.nlonp4 = input.grid.Nlonp4();
    hg.dlamda = constants.Dlamda();
    hg.cor.assign(static_cast<std::size_t>(hg.nlat + 1), 0.0);
    hg.cs.assign(static_cast<std::size_t>(hg.nlat + 1), 0.0);
    hg.tanphi.assign(static_cast<std::size_t>(hg.nlat + 1), 0.0);
    for (int j = 1; j <= hg.nlat; ++j) {
      hg.cor[static_cast<std::size_t>(j)] = constants.Cor(j);
      hg.cs[static_cast<std::size_t>(j)] = constants.Cs(j);
      hg.tanphi[static_cast<std::size_t>(j)] = constants.TanPhi(j);
    }
    hough.co.dz = constants.Dz();
    hough.co.pi = DerivedConstants::Pi();
    hough.co.freq_semidi = 4.0 * hough.co.pi / (24.0 * 3600.0);
    hough.semidiurnal = BuildSemidiurnalTide(input.tide, hg, hough.co);
    hough.diurnal = BuildDiurnalTide(input.tide2, hg, hough.co);
    hough.use_semidiurnal = input.boundary.gswm_mi_sdi.empty();
    hough.use_diurnal = input.boundary.gswm_mi_di.empty();
  }
  // soldata.F rd_soldata reads once at init; get_soldata interpolates per step.
  // Placed before step_config since assignments below take its address.
  std::optional<SeeTable> see_table;
  if (!input.forcing.see_ncfile.empty()) {
    auto see_path = ResolveDataPath(input.forcing.see_ncfile);
    if (!see_path) return std::unexpected(see_path.error());
    auto loaded = LoadSee(*see_path);
    if (!loaded) return std::unexpected(loaded.error());
    see_table = std::move(*loaded);
  }
  TemperatureStepConfig step_config;
  step_config.constants = &constants;
  step_config.grid = &input.grid;
  step_config.domain = &*domain;
  step_config.ntask_lon = ntask_lon;
  step_config.ntask_lat = ntask_lat;
  step_config.year = input.calendar.start_year;
  step_config.calendar_start_day = input.calendar.start_day;
  step_config.calendar_advance = input.calendar.advance;
  step_config.f107 = input.forcing.f107;
  step_config.f107a = input.forcing.f107a;
  step_config.joulefac = input.forcing.joulefac;
  step_config.ionosphere = input.ionosphere;
  step_config.nstep_sub = input.nstep_sub;
  step_config.oplus_scratch = &oplus_scratch;
  step_config.oplus_magnetic = &oplus_magnetic;
  step_config.physics = input.physics;
  step_config.power = input.forcing.power;
  step_config.ctpoten = input.forcing.ctpoten;
  // Remains 0 when BY is unset; prepare updates live.by when a constant, time series, or IMF file is given.
  step_config.by_imf = input.forcing.by_imf;
  step_config.potential_model = input.forcing.potential_model;
  step_config.tides = &*tides;
  // Presence bitmask for [mi_di, mi_sdi, nm_di, nm_sdi] (file order); in
  // SABER/TIDI/CTMT mode `tides` is empty anyway, so the mask is still set while
  // prepare swaps in the empty set as a whole.
  step_config.gswm_present = {
      !input.boundary.gswm_mi_di.empty(), !input.boundary.gswm_mi_sdi.empty(),
      !input.boundary.gswm_nm_di.empty(), !input.boundary.gswm_nm_sdi.empty()};
  step_config.hough = use_climatology ? nullptr : &hough;
  step_config.duff = input.duff;
  step_config.bgrd = bgrd ? &*bgrd : nullptr;
  step_config.step_seconds = input.step_seconds;
  step_config.saber = saber ? &*saber : nullptr;
  step_config.tidi = tidi ? &*tidi : nullptr;
  step_config.ctmt = ctmt ? &*ctmt : nullptr;
  step_config.see = see_table ? &*see_table : nullptr;
  step_config.boundary = &boundary;
  step_config.work = &work;
  step_config.magnetic = &magnetic;
  step_config.geometry = &*geometry;
  step_config.minor_n2d = &minor_n2d;
  step_config.minor_n4s = &minor_n4s;
  step_config.minor_no = &minor_no;
  step_config.minor_ar = &minor_ar;
  step_config.minor_scratch = &minor_scratch;
  step_config.o2o_fs = &o2o_fs;
  step_config.major_scratch = &major_scratch;

  // init.F:206 reads he_coefs and runs setfft only when calc_helium=1. When the
  // coefficient grid differs from the model grid, Laplacian runs interp2d per
  // laplacian.F. Must outlive the main loop.
  std::optional<SpectralLaplacian> helium_lap;
  if (input.physics.calc_helium) {
    auto path = ResolveDataPath(input.forcing.he_coefs);
    if (!path) return std::unexpected(path.error());
    auto coefs = LoadHeliumCoefs(*path);
    if (!coefs) return std::unexpected(coefs.error());
    auto lap = SpectralLaplacian::Create(std::move(*coefs));
    if (!lap) return std::unexpected(lap.error());
    helium_lap = std::move(*lap);
    step_config.helium_lap = &*helium_lap;
  }

  // advance.F:184. doEclipse defaults to off; empty path uses $TIEGCM_DATA/eclipse_list.nc.
  // Catalog must outlive the main loop: circumferential quantities persist across longitudes.
  std::optional<EclipseCatalog> eclipse;
  if (input.physics.eclipse) {
    const std::filesystem::path configured = input.physics.eclipse_list.empty()
                                                 ? "data/eclipse_list.nc"
                                                 : input.physics.eclipse_list;
    auto path = ResolveDataPath(configured);
    if (!path) return std::unexpected(path.error());
    auto loaded = EclipseCatalog::Load(*path);
    if (!loaded) return std::unexpected(loaded.error());
    eclipse = std::move(*loaded);
    step_config.eclipse = &*eclipse;
  }

  // input.F:720. saps defaults to off; empty path uses $TIEGCM_DATA/subaur_data.nc.
  std::optional<SapsTable> saps;
  if (input.physics.saps) {
    const std::filesystem::path configured = input.physics.subaur_data.empty()
                                                 ? "data/subaur_data.nc"
                                                 : input.physics.subaur_data;
    auto path = ResolveDataPath(configured);
    if (!path) return std::unexpected(path.error());
    auto loaded = SapsTable::Load(*path);
    if (!loaded) return std::unexpected(loaded.error());
    saps = std::move(*loaded);
    step_config.saps = &*saps;
  }
  if (input.forcing.kp_set) step_config.kp = input.forcing.kp;

  // define_phim3d runs once before the main loop. When DYNAMO=0, source
  // potential is already zeroed, no session is created, and potential hooks are
  // empty. When np>1, each rank builds an identical router and session from the
  // gathered global fields (see dynamo_driver gather and write-back).
  std::optional<DynamoSession> dynamo_session;
  if (input.physics.dynamo) {
    auto opened = OpenDynamo(input.grid, *domain, *geometry, mgrid, state);
    if (!opened) {
      return std::unexpected(opened.error());
    }
    dynamo_session = std::move(*opened);
  }

  // advance.F:232 computes subsolar point every step. When aurora is on,
  // AdvanceDynamics reads dipole longitude; when off, there are no readers.
  // The pointer is copied by value into TemperatureHooks, so `sun` must outlive the main loop.
  SunLocation sun;
  step_config.sun = &sun;
  const std::string potential = UpperCopy(input.forcing.potential_model);
  const PotentialModelKind potential_kind = ClassifyPotentialModel(potential);
  const bool use_weimer = potential_kind.weimer05;
  const bool use_none = potential_kind.ZeroPotential();
  const bool weimer_prefix = potential_kind.WeimerPrefix();
  if (!potential.empty() && !potential_kind.Known()) {
    return std::unexpected("potential_model 还没接: " + potential);
  }
  if (weimer_prefix &&
      (input.forcing.kp_set || !input.forcing.kp_time.empty())) {
    return std::unexpected("WEIMER 不能同时给 kp");
  }
  bool magnetic_electric = false;
  for (const std::string& name : input.secondary.fields) {
    if (name == "ED1" || name == "ED2") {
      magnetic_electric = true;
    }
  }
  const auto user_gave = [](bool constant,
                            const std::vector<IndexSample>& series) {
    return constant || !series.empty();
  };
  const bool bx_user =
      user_gave(input.forcing.bx_imf_set, input.forcing.bx_imf_time);
  const bool by_user =
      user_gave(input.forcing.by_imf_set, input.forcing.by_imf_time);
  const bool bz_user =
      user_gave(input.forcing.bz_imf_set, input.forcing.bz_imf_time);
  const bool swvel_user =
      user_gave(input.forcing.swvel_set, input.forcing.swvel_time);
  const bool swden_user =
      user_gave(input.forcing.swden_set, input.forcing.swden_time);
  const bool power_user =
      user_gave(input.forcing.power_set, input.forcing.power_time);
  const bool ctpoten_user =
      user_gave(input.forcing.ctpoten_set, input.forcing.ctpoten_time);
  const bool kp_user = user_gave(input.forcing.kp_set, input.forcing.kp_time);
  const bool f107_user =
      user_gave(input.forcing.f107_set, input.forcing.f107_time);
  const bool f107a_user =
      user_gave(input.forcing.f107a_set, input.forcing.f107a_time);
  std::optional<ImfTable> imf_table;
  if (!input.forcing.imf_ncfile.empty()) {
    auto imf_path = ResolveDataPath(input.forcing.imf_ncfile);
    if (!imf_path) return std::unexpected(imf_path.error());
    auto loaded = LoadImf(*imf_path);
    if (!loaded) return std::unexpected(loaded.error());
    imf_table = std::move(*loaded);
  }
  std::optional<GpiTable> gpi_table;
  if (!input.forcing.gpi_ncfile.empty()) {
    auto gpi_path = ResolveDataPath(input.forcing.gpi_ncfile);
    if (!gpi_path) return std::unexpected(gpi_path.error());
    auto loaded = GpiTable::Load(*gpi_path);
    if (!loaded) return std::unexpected(loaded.error());
    gpi_table = std::move(*loaded);
  }
  if (!power_user && !weimer_prefix && !gpi_table && !kp_user) {
    return std::unexpected("forcing 缺 power");
  }
  std::unique_ptr<HighLatPotential> high_lat_model;
  HighLatOutput high_lat_state;
  AuroraGeometry weimer_oval;
  if (weimer_prefix) {
    if ((!by_user && !imf_table) || (!bz_user && !imf_table) ||
        (!swvel_user && !imf_table) || (!swden_user && !imf_table)) {
      return std::unexpected(
          "WEIMER 的 by_imf、bz_imf、swvel、swden 需要常值、时间序列或 "
          "imf_ncfile");
    }
  }
  if (use_weimer) {
    const std::filesystem::path coef_path =
        input.forcing.wei05sc.empty() ? std::filesystem::path("data/wei05sc.nc")
                                      : input.forcing.wei05sc;
    auto resolved = ResolveDataPath(coef_path);
    if (!resolved) return std::unexpected(resolved.error());
    auto model = MakeHighLatPotential("WEIMER", resolved->string());
    if (!model) return std::unexpected(model.error());
    high_lat_model = std::move(*model);
    step_config.high_lat = &high_lat_state;
    step_config.aurora_geometry = &weimer_oval;
  }
  const std::vector<TimedValue> bx_time = ToTimed(input.forcing.bx_imf_time);
  const std::vector<TimedValue> by_time = ToTimed(input.forcing.by_imf_time);
  const std::vector<TimedValue> bz_time = ToTimed(input.forcing.bz_imf_time);
  const std::vector<TimedValue> swvel_time = ToTimed(input.forcing.swvel_time);
  const std::vector<TimedValue> swden_time = ToTimed(input.forcing.swden_time);
  const std::vector<TimedValue> power_series =
      ToTimed(input.forcing.power_time);
  const std::vector<TimedValue> ctpoten_series =
      ToTimed(input.forcing.ctpoten_time);
  const std::vector<TimedValue> kp_series = ToTimed(input.forcing.kp_time);
  const std::vector<TimedValue> f107_series = ToTimed(input.forcing.f107_time);
  const std::vector<TimedValue> f107a_series =
      ToTimed(input.forcing.f107a_time);
  const std::vector<TimedValue> al_series = ToTimed(input.forcing.al_time);
  struct LiveImf {
    double bx = 0;
    double by = 0;
    double bz = 0;
    double swvel = 0;
    double swden = 0;
    double power = 0;
    double f107 = 0;
    double f107a = 0;
    double ctpoten = 0;
    double kp = 1.0e36;
    double al = 1.0e36;
  };
  LiveImf live;
  live.bx = input.forcing.bx_imf;
  live.by = input.forcing.by_imf;
  live.bz = input.forcing.bz_imf;
  live.swvel = input.forcing.swvel;
  live.swden = input.forcing.swden;
  live.power = input.forcing.power;
  live.f107 = input.forcing.f107;
  live.f107a = input.forcing.f107a;
  live.ctpoten = input.forcing.ctpoten;
  live.kp = input.forcing.kp;
  live.al = input.forcing.al;
  // `live` starts from constants and is overwritten per step by time
  // series/GPI. Pointers stay attached: without overrides they read the constant.
  step_config.power_now = &live.power;
  step_config.by_imf_now = &live.by;
  step_config.f107_now = &live.f107;
  step_config.f107a_now = &live.f107a;
  step_config.ctpoten_now = &live.ctpoten;
  step_config.kp_now = &live.kp;
  std::optional<AmieTable> amie_table;
  AmieSample amie_now;
  std::vector<double> amie_rlatm;
  if (!input.forcing.amienh.empty() || !input.forcing.amiesh.empty()) {
    std::filesystem::path north;
    std::filesystem::path south;
    if (!input.forcing.amienh.empty()) {
      auto path = ResolveDataPath(input.forcing.amienh);
      if (!path) return std::unexpected(path.error());
      north = *path;
    }
    if (!input.forcing.amiesh.empty()) {
      auto path = ResolveDataPath(input.forcing.amiesh);
      if (!path) return std::unexpected(path.error());
      south = *path;
    }
    auto loaded = LoadAmie(north, south);
    if (!loaded) return std::unexpected(loaded.error());
    amie_table = std::move(*loaded);
    const int nlonp4 = input.grid.Nlon() + 4;
    const int nlat = input.grid.Nlat();
    amie_rlatm.resize(static_cast<std::size_t>(nlonp4) * nlat);
    for (int j = 1; j <= nlat; ++j) {
      for (int i = 1; i <= nlonp4; ++i) {
        amie_rlatm[static_cast<std::size_t>(j - 1) * nlonp4 + (i - 1)] =
            oplus_magnetic.rlatm(i, j);
      }
    }
    step_config.amie = &amie_now;
  }
  std::optional<MageImport> gamera;
  std::optional<OneWayFile> oneway_file;
  std::vector<double> oneway_glon;
  std::vector<double> oneway_glat;
  Geo2MagWeights oneway_weights;
  if (input.physics.oneway) {
    if (!input.physics.gamera) {
      return std::unexpected("oneway 需要同时打开 gamera");
    }
    if (input.physics.mixfile.empty()) {
      return std::unexpected("oneway 需要 mixfile");
    }
    auto path = ResolveDataPath(input.physics.mixfile);
    if (!path) return std::unexpected(path.error());
    auto opened = OpenOneWayFile(path->string());
    if (!opened) return std::unexpected(opened.error());
    oneway_file = std::move(*opened);
    const int nlon = input.grid.Nlon();
    const int nlat = input.grid.Nlat();
    oneway_glon.resize(static_cast<std::size_t>(nlon));
    oneway_glat.resize(static_cast<std::size_t>(nlat));
    for (int i = 1; i <= nlon; ++i) {
      oneway_glon[static_cast<std::size_t>(i - 1)] = input.grid.Glon(i);
    }
    for (int j = 1; j <= nlat; ++j) {
      oneway_glat[static_cast<std::size_t>(j - 1)] = input.grid.Glat(j);
    }
    const int nmlonp1 = mgrid.nmlon + 1;
    std::vector<double> gdlat(static_cast<std::size_t>(nmlonp1) * mgrid.nmlat);
    std::vector<double> gdlon(gdlat.size());
    const double rtd = 180.0 / (4.0 * std::atan(1.0));
    for (int j = 1; j <= mgrid.nmlat; ++j) {
      for (int i = 1; i <= nmlonp1; ++i) {
        const auto geo =
            apex.Q2g(mgrid.ylatm[static_cast<std::size_t>(j - 1)] * rtd,
                     mgrid.ylonm[static_cast<std::size_t>(i - 1)] * rtd, 130.0);
        if (geo.ier != 0) {
          return std::unexpected("oneway 的 apex_q2g 失败");
        }
        const std::size_t at =
            static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
        gdlat[at] = geo.gdlat_deg;
        gdlon[at] = geo.gdlon_deg;
      }
    }
    auto weights =
        MakeGeo2MagWeights(nlon, nlat, mgrid.nmlon, mgrid.nmlat, gdlat, gdlon);
    if (!weights) return std::unexpected(weights.error());
    oneway_weights = std::move(*weights);
    auto fields =
        SampleOneWay(*oneway_file, oneway_glon, oneway_glat,
                     input.calendar.start_year, input.calendar.start_day, 0.0);
    if (!fields) return std::unexpected(fields.error());
    auto phihm = Pot2Mag(nlon, nlat, mgrid.nmlon, mgrid.nmlat, fields->gpotm,
                         oneway_weights);
    if (!phihm) return std::unexpected(phihm.error());
    std::vector<double> gmlat(static_cast<std::size_t>(mgrid.nmlat));
    for (int j = 0; j < mgrid.nmlat; ++j) {
      gmlat[static_cast<std::size_t>(j)] =
          mgrid.ylatm[static_cast<std::size_t>(j)] * rtd;
    }
    std::vector<double> zero_geo(
        static_cast<std::size_t>(nlat + 2) * (nlon + 1) * 2, 0.0);
    std::vector<double> zero_apex(
        static_cast<std::size_t>(mgrid.nmlat) * nmlonp1 * 2, 0.0);
    auto bounds = ImportMage(nlon, nlat, mgrid.nmlon, mgrid.nmlat, zero_geo,
                             zero_apex, gmlat);
    if (!bounds) return std::unexpected(bounds.error());
    MageImport imported;
    imported.geng = std::move(fields->geng);
    imported.gflx = std::move(fields->gflx);
    imported.apotm = std::move(*phihm);
    imported.aflxm.assign(static_cast<std::size_t>(nmlonp1) * mgrid.nmlat, 0.0);
    imported.aurllb_n = bounds->aurllb_n;
    imported.aurllb_s = bounds->aurllb_s;
    gamera = std::move(imported);
    step_config.gamera = &*gamera;
  } else if (input.physics.gamera && remix_live) {
    const int nlon = input.grid.Nlon();
    const int nlat = input.grid.Nlat();
    std::vector<double> glat(static_cast<std::size_t>(nlat));
    std::vector<double> glon(static_cast<std::size_t>(nlon));
    for (int i = 1; i <= nlon; ++i) {
      glon[static_cast<std::size_t>(i - 1)] = input.grid.Glon(i);
    }
    for (int j = 1; j <= nlat; ++j) {
      glat[static_cast<std::size_t>(j - 1)] = input.grid.Glat(j);
    }
    const double rtd = 180.0 / (4.0 * std::atan(1.0));
    std::vector<double> gmlat(static_cast<std::size_t>(mgrid.nmlat));
    std::vector<double> gmlon(static_cast<std::size_t>(mgrid.nmlon + 1));
    for (int j = 0; j < mgrid.nmlat; ++j) {
      gmlat[static_cast<std::size_t>(j)] =
          mgrid.ylatm[static_cast<std::size_t>(j)] * rtd;
    }
    for (int i = 0; i <= mgrid.nmlon; ++i) {
      gmlon[static_cast<std::size_t>(i)] =
          mgrid.ylonm[static_cast<std::size_t>(i)] * rtd;
    }
    if (rank == 0) {
      auto sent = SendRemixGrid(*remix_link, glat, glon, gmlat, gmlon);
      if (!sent) return std::unexpected(sent.error());
    }
    MPI_Barrier(ModelComm());
    MageImport imported;
    imported.geng.assign(static_cast<std::size_t>(nlon + 4) * nlat, 0.0);
    imported.gflx.assign(imported.geng.size(), 0.0);
    imported.apotm.assign(
        static_cast<std::size_t>(mgrid.nmlon + 1) * mgrid.nmlat, 0.0);
    imported.aflxm.assign(imported.apotm.size(), 0.0);
    gamera = std::move(imported);
    step_config.gamera = &*gamera;
  } else if (input.physics.gamera) {
    if (input.physics.gamera_ncfile.empty()) {
      return std::unexpected("GAMERA 需要 gamera_ncfile");
    }
    auto path = ResolveDataPath(input.physics.gamera_ncfile);
    if (!path) return std::unexpected(path.error());
    std::vector<double> gmlat(static_cast<std::size_t>(mgrid.nmlat));
    constexpr double kRtd = 180.0 / 3.14159265358979323846;
    for (int j = 0; j < mgrid.nmlat; ++j) {
      gmlat[static_cast<std::size_t>(j)] =
          mgrid.ylatm[static_cast<std::size_t>(j)] * kRtd;
    }
    auto loaded =
        LoadMageSnapshot(path->string(), input.grid.Nlon(), input.grid.Nlat(),
                         mgrid.nmlon, mgrid.nmlat, gmlat);
    if (!loaded) return std::unexpected(loaded.error());
    gamera = std::move(*loaded);
    step_config.gamera = &*gamera;
  }
  LoopHooks hooks = TemperatureHooks(step_config);
  // HIDRA grid handshake (three hidra cases of initialize_coupling): rank 0 sends
  // 7 packets when peer exists. Send-only; SendHidraGrid returns immediately if no peer (rank<0).
  if (remix_link && remix_link->remix != MPI_COMM_NULL) {
    const int hidra_ids[3] = {kTiegcmAppId + kHidraId, kTiegcmAppId + kHidraNId,
                              kTiegcmAppId + kHidraSId};
    const int hidra_ranks[3] = {remix_link->hidra_rank,
                                remix_link->hidra_n_rank,
                                remix_link->hidra_s_rank};
    for (int h = 0; h < 3; ++h) {
      if (hidra_ranks[h] < 0) continue;
      auto sent =
          SendHidraGrid(remix_link->remix, hidra_ranks[h], hidra_ids[h],
                        input.grid, constants.P0());
      if (!sent) return std::unexpected(sent.error());
    }
  }
  // Per-phase timing (matching Fortran's timer summary). Wraps each hook with
  // steady_clock only: call order and numerical values are unchanged; rank 0 prints at the end.
  struct PhaseClock {
    double prepare = 0.0;
    double potential = 0.0;
    double step = 0.0;
    double dynamo = 0.0;
    double write = 0.0;
    double halo = 0.0;
  };
  PhaseClock phases;
  using PhaseTime = std::chrono::steady_clock;
  struct PhaseGuard {
    double* slot;
    PhaseTime::time_point start;
    ~PhaseGuard() {
      *slot += std::chrono::duration<double>(PhaseTime::now() - start).count();
    }
  };
  auto step_body = std::move(hooks.step);
  hooks.step = [&phases, step_body = std::move(step_body)](
                   int istep, ModelTime time,
                   State* state) -> std::expected<void, std::string> {
    const PhaseGuard guard{&phases.step, PhaseTime::now()};
    return step_body(istep, time, state);
  };
  auto halo_body = std::move(hooks.halo);
  hooks.halo = [&phases, halo_body = std::move(halo_body)](
                   State* state) -> std::expected<void, std::string> {
    const PhaseGuard guard{&phases.halo, PhaseTime::now()};
    return halo_body(state);
  };
  std::optional<NudgeSession> nudge;
  if (input.nudge) {
    bool enabled = false;
    for (const NudgeFieldSpec& field : input.nudge->fields) {
      enabled = enabled || field.lbc || field.volume;
    }
    if (enabled) {
      NudgeSpec spec = *input.nudge;
      spec.start_year = input.calendar.start_year;
      spec.start_day = input.calendar.start_day;
      spec.zibot = input.grid.Zpint(1);
      for (std::filesystem::path& file : spec.files) {
        auto resolved = ResolveDataPath(file);
        if (!resolved) return std::unexpected(resolved.error());
        file = *resolved;
      }
      NudgeAxes axes;
      axes.lon0 = lon0;
      axes.lon1 = lon1;
      axes.lat0 = lat0;
      axes.lat1 = lat1;
      axes.nlevp1 = input.grid.Nlevp1();
      const int nlon = input.grid.Nlon();
      const double dlon = input.grid.Glon(2) - input.grid.Glon(1);
      axes.glon0.assign(static_cast<std::size_t>(input.grid.Nlonp4() + 1), 0.0);
      axes.glon0[1] = input.grid.Glon(1) - 2.0 * dlon;
      axes.glon0[2] = input.grid.Glon(1) - dlon;
      for (int i = 1; i <= nlon; ++i) {
        axes.glon0[static_cast<std::size_t>(i + 2)] = input.grid.Glon(i);
      }
      axes.glon0[static_cast<std::size_t>(nlon + 3)] =
          input.grid.Glon(nlon) + dlon;
      axes.glon0[static_cast<std::size_t>(nlon + 4)] =
          input.grid.Glon(nlon) + 2.0 * dlon;
      axes.glat.assign(static_cast<std::size_t>(input.grid.Nlat() + 1), 0.0);
      axes.zpmid.assign(static_cast<std::size_t>(axes.nlevp1 + 1), 0.0);
      axes.zpint.assign(static_cast<std::size_t>(axes.nlevp1 + 1), 0.0);
      for (int j = 1; j <= input.grid.Nlat(); ++j) {
        axes.glat[static_cast<std::size_t>(j)] = input.grid.Glat(j);
      }
      for (int k = 1; k <= axes.nlevp1; ++k) {
        axes.zpmid[static_cast<std::size_t>(k)] = input.grid.Zpmid(k);
        axes.zpint[static_cast<std::size_t>(k)] = input.grid.Zpint(k);
      }
      auto opened = NudgeSession::Open(spec, axes);
      if (!opened) return std::unexpected(opened.error());
      nudge = std::move(*opened);
    }
  }
  auto lower_boundary = std::move(hooks.prepare);
  hooks.prepare =
      [&apex, &sun, &input, &mgrid, &geometry, &high_lat_model, &high_lat_state,
       &weimer_oval, use_weimer, weimer_prefix, lower_boundary, &phases, &live,
       &imf_table, &gpi_table, &amie_table, &amie_now, &amie_rlatm, &nudge,
       &gamera, &oneway_file, &oneway_glon, &oneway_glat, &oneway_weights,
       &remix_live, &remix_link, &export_zigm1, &export_zigm2, &work, lon0,
       lon1, lat0, lat1, &bx_time, &by_time, &bz_time, &swvel_time, &swden_time,
       &power_series, &ctpoten_series, &kp_series, &f107_series, &f107a_series,
       &al_series, bx_user, by_user, bz_user, swvel_user, swden_user,
       power_user, ctpoten_user, kp_user, f107_user, f107a_user](
          int istep, ModelTime time) -> std::expected<void, std::string> {
    const PhaseGuard guard{&phases.prepare, PhaseTime::now()};
    if (lower_boundary) {
      if (auto updated = lower_boundary(istep, time); !updated) {
        return updated;
      }
    }
    const double secs =
        static_cast<double>(time.hour * 3600 + time.minute * 60 + time.second);
    const CalendarState cal = CalendarOf(
        CalendarState{input.calendar.start_year, input.calendar.start_day},
        time.day, input.calendar.advance > 0);
    sun = apex.Sunloc(cal.year, cal.day, secs);
    if (oneway_file) {
      auto fields = SampleOneWay(*oneway_file, oneway_glon, oneway_glat,
                                 cal.year, cal.day, secs);
      if (!fields) return std::unexpected(fields.error());
      auto phihm = Pot2Mag(input.grid.Nlon(), input.grid.Nlat(), mgrid.nmlon,
                           mgrid.nmlat, fields->gpotm, oneway_weights);
      if (!phihm) return std::unexpected(phihm.error());
      gamera->geng = std::move(fields->geng);
      gamera->gflx = std::move(fields->gflx);
      gamera->apotm = std::move(*phihm);
    }
    if (remix_live) {
      auto exchanged =
          ExchangeRemix(*remix_link, input.grid.Nlon(), input.grid.Nlat(),
                        mgrid.nmlon, mgrid.nmlat, export_zigm1, export_zigm2);
      if (!exchanged) return std::unexpected(exchanged.error());
      const double rtd = 180.0 / (4.0 * std::atan(1.0));
      std::vector<double> gmlat(static_cast<std::size_t>(mgrid.nmlat));
      for (int j = 0; j < mgrid.nmlat; ++j) {
        gmlat[static_cast<std::size_t>(j)] =
            mgrid.ylatm[static_cast<std::size_t>(j)] * rtd;
      }
      auto imported =
          ImportMage(input.grid.Nlon(), input.grid.Nlat(), mgrid.nmlon,
                     mgrid.nmlat, exchanged->gvar, exchanged->avar, gmlat);
      if (!imported) return std::unexpected(imported.error());
      *gamera = std::move(*imported);
    }
    if (amie_table && amie_table->active) {
      AmieTargets targets;
      targets.ylonm = mgrid.ylonm;
      targets.ylatm = mgrid.ylatm;
      targets.nlon = input.grid.Nlon();
      targets.nlat = input.grid.Nlat();
      targets.im = geometry->im;
      targets.jm = geometry->jm;
      targets.dim = geometry->dim;
      targets.djm = geometry->djm;
      targets.rlatm = amie_rlatm;
      targets.nlonp4 = input.grid.Nlon() + 4;
      auto sampled = SampleAmie(&*amie_table, targets, cal.year, cal.day,
                                static_cast<int>(secs), input.forcing.amie_ibkg,
                                sun.dipole_lon_deg);
      if (!sampled) return std::unexpected(sampled.error());
      amie_now = std::move(*sampled);
    }
    live.bx = input.forcing.bx_imf;
    live.by = input.forcing.by_imf;
    live.bz = input.forcing.bz_imf;
    live.swvel = input.forcing.swvel;
    live.swden = input.forcing.swden;
    live.power = input.forcing.power;
    const std::int64_t msecs = static_cast<std::int64_t>(cal.day) * 86400 +
                               time.hour * 3600 + time.minute * 60 +
                               time.second;
    const auto apply_series =
        [&](const std::vector<TimedValue>& series,
            double* slot) -> std::expected<void, std::string> {
      if (series.empty()) return {};
      auto value = InterpIndex(series, msecs, input.forcing.indices_interp);
      if (!value) return std::unexpected(value.error());
      *slot = *value;
      return {};
    };
    if (auto updated = apply_series(bx_time, &live.bx); !updated)
      return updated;
    if (auto updated = apply_series(by_time, &live.by); !updated)
      return updated;
    if (auto updated = apply_series(bz_time, &live.bz); !updated)
      return updated;
    if (auto updated = apply_series(swvel_time, &live.swvel); !updated) {
      return updated;
    }
    if (auto updated = apply_series(swden_time, &live.swden); !updated) {
      return updated;
    }
    if (auto updated = apply_series(power_series, &live.power); !updated) {
      return updated;
    }
    if (auto updated = apply_series(ctpoten_series, &live.ctpoten); !updated) {
      return updated;
    }
    if (auto updated = apply_series(kp_series, &live.kp); !updated) {
      return updated;
    }
    if (auto updated = apply_series(f107_series, &live.f107); !updated) {
      return updated;
    }
    if (auto updated = apply_series(f107a_series, &live.f107a); !updated) {
      return updated;
    }
    if (auto updated = apply_series(al_series, &live.al); !updated) {
      return updated;
    }
    if (imf_table) {
      ImfNeed need;
      need.bx = !bx_user;
      need.by = !by_user;
      need.bz = !bz_user;
      need.swvel = !swvel_user;
      need.swden = !swden_user;
      auto sampled = SampleImf(*imf_table, cal.year, cal.day,
                               static_cast<int>(secs), need);
      if (!sampled) return std::unexpected(sampled.error());
      if (need.bx) live.bx = sampled->bx;
      if (need.by) live.by = sampled->by;
      if (need.bz) live.bz = sampled->bz;
      if (need.swvel) live.swvel = sampled->swvel;
      if (need.swden) live.swden = sampled->swden;
    }
    if (gpi_table) {
      GpiNeed need;
      need.f107 = !f107_user;
      need.f107a = !f107a_user;
      need.power = !power_user;
      need.ctpoten = !ctpoten_user;
      // getgpi does not use user Kp; Kp derivation is handled below per advance.F:292-302.
      need.kp_constant = false;
      auto sampled =
          gpi_table->Sample(cal.year, cal.day, static_cast<int>(secs), need);
      if (!sampled) return std::unexpected(sampled.error());
      if (need.f107) live.f107 = sampled->f107;
      if (need.f107a) live.f107a = sampled->f107a;
      if (need.power) live.power = sampled->power;
      if (need.ctpoten) live.ctpoten = sampled->ctpoten;
      if (!kp_user) live.kp = sampled->fkp;
    }
    // advance.F:292-302: when Kp is provided (constant, time series, or GPI fkp),
    // derive power/ctpoten unless fixed by user. WEIMER does not derive power.
    if (live.kp < 1.0e35) {
      if (!weimer_prefix && !power_user) live.power = HpFromKp(live.kp);
      if (!ctpoten_user) live.ctpoten = CtpotenFromKp(live.kp);
    }
    if (weimer_prefix && !power_user) {
      live.power = HpFromBzSwvel(live.bz, live.swvel);
    }
    if (use_weimer) {
      HighLatInput hin;
      hin.iyear = cal.year;
      hin.iday = cal.day;
      hin.ut_hr = secs / 3600.0;
      hin.by_imf = live.by;
      hin.bz_imf = live.bz;
      hin.swvel = live.swvel;
      hin.swden = live.swden;
      hin.power = live.power;
      constexpr double kDeg = 3.14159265358979323846 / 180.0;
      high_lat_state =
          high_lat_model->Compute(mgrid, sun.dipole_lon_deg * kDeg, hin);
      weimer_oval.theta0 = high_lat_state.theta0;
      weimer_oval.offa = high_lat_state.offa;
      weimer_oval.dskofa = high_lat_state.dskofa;
      weimer_oval.phid = high_lat_state.phid;
      weimer_oval.rrad = high_lat_state.rrad;
    }
    if (nudge) {
      const std::int64_t modelsec =
          (static_cast<std::int64_t>(cal.day) - input.calendar.start_day) *
              86400 +
          time.hour * 3600 + time.minute * 60 + time.second;
      if (auto ready = nudge->Prepare(modelsec); !ready) {
        return std::unexpected(ready.error());
      }
      BlendNudgeLower(*nudge, &work, lon0, lon1, lat0, lat1);
    }
    return {};
  };
  hooks.potential = [&dynamo_session, &phases](
                        int, ModelTime,
                        State* stepped) -> std::expected<void, std::string> {
    const PhaseGuard guard{&phases.potential, PhaseTime::now()};
    if (!dynamo_session) {
      return {};
    }
    return ApplyGeographicElectric(*dynamo_session, stepped);
  };
  // Echo frame has not run pdynamo yet, so these three surfaces are 0. Same-named
  // fields in source history are not read back. With dynamo=0 they stay 0,
  // matching post-init_lbc / pre-pdynamo behavior.
  Surface gzigm1(lon0, lon1, lat0, lat1);
  Surface gzigm2(lon0, lon1, lat0, lat1);
  Surface gnsrhs(lon0, lon1, lat0, lat1);
  hooks.dynamo = [&dynamo_session, &input, &sun, &high_lat_state, &live,
                  &gpi_table, &amie_table, &amie_now, &gamera, &nudge, lon0,
                  lon1, lat0, lat1, use_weimer, use_none, potential_kind,
                  magnetic_electric, &phases, &gzigm1, &gzigm2, &gnsrhs,
                  &remix_live, &remix_link, &domain, ntask_lon, ntask_lat,
                  &export_zigm1, &export_zigm2, &hidra_ranks, &hidra_comms,
                  &hidra_ids, &hidra_live](
                     int, ModelTime time,
                     State* stepped) -> std::expected<void, std::string> {
    const PhaseGuard guard{&phases.dynamo, PhaseTime::now()};
    if (dynamo_session) {
      DynamoForcing forcing;
      // advance.F:292-302: live.ctpoten already holds the current-step value
      // after time-series/GPI/Kp derivation (or the JSON constant when
      // underived); never fall back to the JSON constant based on gpi_table
      // presence, or a Kp-only run without a GPI file would pass 0.0 to dynamo
      // (AuroraConsHeelis(0) gives negative oval radius and all-NaN POTEN).
      forcing.ctpoten = potential_kind.weimer01 ? 1.0e36 : live.ctpoten;
      forcing.by_imf = live.by;
      const bool amie_on = amie_table && amie_now.active;
      const bool amie_off =
          potential_kind.amie && (!amie_table || !amie_now.active);
      forcing.heelis = !use_weimer && !use_none && !amie_on && !amie_off;
      forcing.weimer = use_weimer && !amie_on;
      forcing.none = use_none || amie_off;
      forcing.amie = amie_on;
      forcing.amie_phihm = amie_on ? &amie_now.tiepot : nullptr;
      forcing.amie_crad = amie_now.crad;
      forcing.prescribed = use_weimer && !amie_on ? &high_lat_state : nullptr;
      forcing.current_pg = input.physics.current_pg;
      forcing.current_kq = input.physics.current_kq;
      forcing.sun = &sun;
      forcing.gzigm1 = &gzigm1;
      forcing.gzigm2 = &gzigm2;
      forcing.gnsrhs = &gnsrhs;
      if (remix_live) {
        forcing.export_zigm1 = &export_zigm1;
        forcing.export_zigm2 = &export_zigm2;
      }
      if (gamera) {
        forcing.gamera_apotm = &gamera->apotm;
        forcing.gamera_aurllb_n = gamera->aurllb_n;
        forcing.gamera_aurllb_s = gamera->aurllb_s;
      }
      if (auto solved = SolveDynamo(&*dynamo_session, forcing, stepped,
                                    magnetic_electric);
          !solved) {
        return solved;
      }
    }
    if (nudge) {
      const CalendarState cal = CalendarOf(
          CalendarState{input.calendar.start_year, input.calendar.start_day},
          time.day, input.calendar.advance > 0);
      const std::int64_t modelsec =
          (static_cast<std::int64_t>(cal.day) - input.calendar.start_day) *
              86400 +
          time.hour * 3600 + time.minute * 60 + time.second;
      if (auto ready = nudge->Prepare(modelsec); !ready) {
        return std::unexpected(ready.error());
      }
      BlendNudgeVolume(*nudge, stepped, lon0, lon1, lat0, lat1);
    }
    // Three HIDRA cases of export_mage (advance.F:401): read 9 fields from itp
    // each step and send to peer. Send-only. hidra_live/ranks are consistent
    // across all ranks (rank 0 broadcasts discovery), so all ranks enter gather
    // (on ModelComm) while only rank 0 sends (gated on rank==0 inside ExportHidra).
    // Must not guard on remix_link presence -- non-cpl members have an empty link and would diverge.
    if (hidra_live) {
      for (int h = 0; h < 3; ++h) {
        if (hidra_ranks[h] < 0) continue;
        if (auto sent = ExportHidra(hidra_comms[h], hidra_ranks[h],
                                    hidra_ids[h], *stepped, stepped->itp,
                                    input.grid, *domain, ntask_lon,
                                    ntask_lat);
            !sent) {
          return sent;
        }
      }
    }
    return {};
  };
  const std::vector<std::string> secondary_names =
      WithMandatorySecondaryNames(input.secondary.fields);
  HistoryCursor primary_cursor;
  HistoryCursor secondary_cursor;
  const LowerBoundaries lower{&work.tlbc,    &work.ulbc,    &work.vlbc,
                              &work.tlbc_nm, &work.ulbc_nm, &work.vlbc_nm,
                              &gzigm1,       &gzigm2,       &gnsrhs};
  // delhist_secs defaults to the first window and is refilled per frame from the
  // matched window (multi-window intervals may differ; header matches actual
  // volume write interval, matching Fortran per-volume h%delhsecs).
  HistoryNotes primary_notes{
      static_cast<int>(input.primary.series.front().interval.Seconds()),
      input.forcing.potential_model,
      input.calendar.start_year,
      input.source.start,
      input.step_seconds,
      input.calendar.advance};
  HistoryNotes secondary_notes{
      static_cast<int>(input.secondary.series.front().interval.Seconds()),
      input.forcing.potential_model,
      input.calendar.start_year,
      input.source.start,
      input.step_seconds,
      input.calendar.advance};
  for (HistoryNotes* notes : {&primary_notes, &secondary_notes}) {
    notes->p0 = constants.P0() * 1.0e-3;
    notes->p0_model = constants.P0();
    notes->grav = constants.Grav();
    notes->dtide = input.tide2;
    notes->sdtide = input.tide;
    notes->joulefac = input.forcing.joulefac;
    // Fortran hist.F:262-266: GAMERA build sets coupled_mage=1; C++ follows config.
    notes->coupled_mage = input.physics.gamera ? 1 : 0;
  }
  // dispose.F:init_dispose: only rank 0 creates the script when hpss_path is non-empty.
  std::optional<DisposeScript> dispose;
  if (rank == 0 && !input.hpss_path.empty()) {
    auto opened = DisposeScript::Open(static_cast<int>(::getpid()),
                                      input.hpss_path);
    if (!opened) {
      return std::unexpected(opened.error());
    }
    dispose = std::move(*opened);
  }
  hooks.write = [&input, &domain, ntask_lon, ntask_lat, &work, &secondary_names,
                 &primary_cursor, &secondary_cursor, &lower, &primary_notes,
                 &secondary_notes, &phases, &oplus_magnetic, &live,
                 &high_lat_state, &gpi_table, &amie_table, &amie_now, &gamera,
                 &weimer_oval, &constants, use_weimer, use_none, potential_kind,
                 kp_user, &dynamo_session, &dispose](
                    int istep, ModelTime time, int time_level,
                    const WriteDecision& due, const State& state) {
    const PhaseGuard guard{&phases.write, PhaseTime::now()};
    const auto fill_notes = [&](HistoryNotes* notes,
                                const std::filesystem::path& output) {
      notes->source_file = input.source.file.string();
      notes->output_file = output.string();
      const bool f107_live = ((gpi_table && !input.forcing.f107_set) ||
                              !input.forcing.f107_time.empty()) &&
                             istep > 0;
      const bool f107a_live = ((gpi_table && !input.forcing.f107a_set) ||
                               !input.forcing.f107a_time.empty()) &&
                              istep > 0;
      // kp_user also derives ctpoten (advance.F:292-302), so it counts as a live source.
      const bool ctpoten_live =
          ((gpi_table && !input.forcing.ctpoten_set) ||
           !input.forcing.ctpoten_time.empty() || kp_user) &&
          istep > 0;
      notes->f107 = f107_live ? live.f107 : input.forcing.f107;
      notes->f107a = f107a_live ? live.f107a : input.forcing.f107a;
      notes->hpower = live.power;
      // Kp is written only when user gives a constant or time series; GPI fkp is
      // only used to derive power/ctpoten and feed SAPS, leaving Fortran h%kp at spval.
      notes->kp = kp_user ? live.kp : 1.0e36;
      // AL has no physics readers; series takes effect after the echo frame (echo writes constant or 1e36).
      notes->al = (input.forcing.al_set ||
                   (!input.forcing.al_time.empty() && istep > 0))
                      ? live.al
                      : 1.0e36;
      notes->colfac = input.ionosphere.colfac;
      if (potential_kind.weimer01) {
        notes->ctpoten = 1.0e36;
      } else if (istep == 0 || (!use_weimer && !use_none)) {
        notes->ctpoten = ctpoten_live ? live.ctpoten : input.forcing.ctpoten;
      } else if (use_none) {
        notes->ctpoten = 0;
      } else {
        notes->ctpoten = high_lat_state.ctpoten;
      }
      const auto sample = [&](bool constant,
                              const std::vector<IndexSample>& series,
                              double value) {
        if (constant || (istep > 0 && (!series.empty() ||
                                       !input.forcing.imf_ncfile.empty()))) {
          return value;
        }
        return 1.0e36;
      };
      notes->bximf =
          sample(input.forcing.bx_imf_set, input.forcing.bx_imf_time, live.bx);
      notes->byimf =
          sample(input.forcing.by_imf_set, input.forcing.by_imf_time, live.by);
      notes->bzimf =
          sample(input.forcing.bz_imf_set, input.forcing.bz_imf_time, live.bz);
      notes->swvel =
          sample(input.forcing.swvel_set, input.forcing.swvel_time, live.swvel);
      notes->swden =
          sample(input.forcing.swden_set, input.forcing.swden_time, live.swden);
      notes->files.gswm_mi_di = input.boundary.gswm_mi_di.string();
      notes->files.gswm_mi_sdi = input.boundary.gswm_mi_sdi.string();
      notes->files.gswm_nm_di = input.boundary.gswm_nm_di.string();
      notes->files.gswm_nm_sdi = input.boundary.gswm_nm_sdi.string();
      notes->files.saber = input.boundary.saber_ncfile.string();
      notes->files.tidi = input.boundary.tidi_ncfile.string();
      notes->files.ctmt = input.boundary.ctmt_ncfile.string();
      notes->files.gpi = input.forcing.gpi_ncfile.string();
      notes->files.see = input.forcing.see_ncfile.string();
      notes->files.imf = input.forcing.imf_ncfile.string();
      notes->files.amienh = input.forcing.amienh.string();
      notes->files.amiesh = input.forcing.amiesh.string();

      // aurora_cons at advance.F:444 is called unconditionally, so e1..crit2 in
      // history do not depend on physics.aurora. Uses the same final oval as ApplyAurora.
      AuroraForcing aurora_notes;
      aurora_notes.power = live.power;
      aurora_notes.ctpoten = notes->ctpoten;
      aurora_notes.by_imf = live.by;
      aurora_notes.heelis = potential_kind.heelis;
      if (use_weimer) {
        aurora_notes.geometry = &weimer_oval;
      }
      if (amie_table && amie_now.active) {
        aurora_notes.amie = true;
        aurora_notes.amie_crad = amie_now.crad;
        aurora_notes.amie_phida = amie_now.phida;
        aurora_notes.amie_hpi_south = amie_now.hpi_south;
        aurora_notes.amie_hpi_north = amie_now.hpi_north;
      }
      const AuroraOval oval = ResolveAuroraOval(aurora_notes);
      notes->e1 = oval.e1;
      notes->e2 = oval.e2;
      notes->h1 = oval.h1;
      notes->h2 = oval.h2;
      notes->alfac = oval.alfac;
      notes->ec = oval.ec;
      notes->alfad = oval.alfad;
      notes->ed = oval.ed;
      const std::array<double, 2> crit = AuroraCriticalDegrees(
          oval, gamera.has_value(), gamera ? gamera->aurllb_n : 0.0,
          gamera ? gamera->aurllb_s : 0.0);
      notes->crit1 = crit[0];
      notes->crit2 = crit[1];
    };
    if (due.primary) {
      const HistoryPlacement placed = PlaceHistoryFrame(
          &primary_cursor, due.new_primary_series, input.primary.max_histories);
      // Multi-window intervals may differ: header delhist_secs tracks the matched window.
      if (due.primary_series >= 0) {
        primary_notes.delhist_secs = static_cast<int>(
            input.primary.series[static_cast<std::size_t>(due.primary_series)]
                .interval.Seconds());
      }
      fill_notes(&primary_notes,
                 HistoryVolumePath(input.primary.output, placed.volume));
      auto wrote = WritePrimaryFrame(
          HistoryVolumePath(input.primary.output, placed.volume), input.grid,
          *domain, ntask_lon, ntask_lat, time, PrimaryHistoryNames(), state,
          time_level, placed.new_file, primary_notes, &lower);
      if (!wrote) {
        return wrote;
      }
      // output.F:203-204: record hsi put after each volume is written (only if script was opened).
      if (dispose) {
        if (auto logged = dispose->Add(
                HistoryVolumePath(input.primary.output, placed.volume)
                    .string(),
                "primary history");
            !logged) {
          return logged;
        }
      }
    }
    if (due.secondary) {
      const HistoryPlacement placed =
          PlaceHistoryFrame(&secondary_cursor, due.new_secondary_series,
                            input.secondary.max_histories);
      if (due.secondary_series >= 0) {
        secondary_notes.delhist_secs = static_cast<int>(
            input.secondary.series[static_cast<std::size_t>(due.secondary_series)]
                .interval.Seconds());
      }
      fill_notes(&secondary_notes,
                 HistoryVolumePath(input.secondary.output, placed.volume));
      SecondarySources sources;
      sources.state = &state;
      sources.zg = &work.zg;
      sources.qji_tn = &work.qji_tn;
      sources.co2_cool = &work.co2_cool;
      sources.no_cool = &work.no_cool;
      sources.heating = &work.heating;
      sources.den = &work.den;
      sources.km = &work.km;
      sources.bx = &oplus_magnetic.bx;
      sources.by = &oplus_magnetic.by;
      sources.bz = &oplus_magnetic.bz;
      sources.bmag = &oplus_magnetic.bmod2;
      // QAMIE1/QWIND1 and SIGMA1/SIGMA2 from dyndiag: computed only when amie is
      // active (iamie>0 gate in dynamics_step); attach pointers and enable flag
      // only then, otherwise leave null so writer skips unproduced fields.
      if (amie_table && amie_now.active) {
        sources.qamie_sec = &work.qamie_sec;
        sources.qwind_sec = &work.qwind_sec;
        sources.dyndiag = true;
        sources.ped_sec = &work.ped_sec;
        sources.hall_sec = &work.hall_sec;
        sources.qjoule_sec = &work.qjoule_sec;
        sources.work_sec = &work.work_sec;
        sources.wtot_sec = &work.wtot_sec;
        sources.fwindu_sec = &work.fwindu_sec;
        sources.fwindv_sec = &work.fwindv_sec;
        sources.famieu_sec = &work.famieu_sec;
        sources.famiev_sec = &work.famiev_sec;
        sources.fwind_sec = &work.fwind_sec;
        sources.famie_sec = &work.famie_sec;
        sources.qjh_tot_sec = &work.qjh_tot_sec;
        sources.tiepot = &amie_now.tiepot;
        sources.tieekv = &amie_now.tieekv;
        sources.tieefx = &amie_now.tieefx;
        sources.potg = &amie_now.potg;
        sources.ekvg = &amie_now.ekvg;
        sources.efxg = &amie_now.efxg;
      }
      if (input.physics.aurora) {
        sources.cusp = &work.cusp;
        sources.drizzle = &work.drizzle;
        sources.alfa = &work.alfa;
        sources.nflux = &work.nflux;
        sources.eflux = &work.eflux;
      }
      if (dynamo_session) {
        if (!dynamo_session->phim2d.empty()) {
          sources.phim2d = &dynamo_session->phim2d;
        }
        if (!dynamo_session->ed1.empty()) {
          sources.ed1 = &dynamo_session->ed1;
        }
        if (!dynamo_session->ed2.empty()) {
          sources.ed2 = &dynamo_session->ed2;
        }
        if (!dynamo_session->jqr.empty()) {
          sources.jqr = &dynamo_session->jqr;
        }
        if (!dynamo_session->je13d.empty()) {
          sources.je1 = &dynamo_session->je13d;
        }
        if (!dynamo_session->je23d.empty()) {
          sources.je2 = &dynamo_session->je23d;
        }
        if (!dynamo_session->kqphi.empty()) {
          sources.kqphi = &dynamo_session->kqphi;
        }
        if (!dynamo_session->kqlam.empty()) {
          sources.kqlam = &dynamo_session->kqlam;
        }
        if (!dynamo_session->zmag.empty()) {
          sources.zmag = &dynamo_session->zmag;
        }
      }
      sources.step_fields = istep > 0;
      auto wrote = WriteSecondaryFrame(
          HistoryVolumePath(input.secondary.output, placed.volume), input.grid,
          *domain, ntask_lon, ntask_lat, time, secondary_names, sources,
          time_level, placed.new_file, secondary_notes, &lower,
          input.secondary.sech_nbyte);
      if (!wrote) {
        return wrote;
      }
      if (dispose) {
        if (auto logged = dispose->Add(
                HistoryVolumePath(input.secondary.output, placed.volume)
                    .string(),
                "secondary history");
            !logged) {
          return logged;
        }
      }
    }
    return std::expected<void, std::string>{};
  };

  TimeLoop loop;
  loop.start = input.primary.series.front().start;
  loop.start_year = input.calendar.start_year;
  loop.start_day = input.calendar.start_day;
  loop.calendar_advance = input.calendar.advance;
  loop.step_seconds = input.step_seconds;
  loop.nstep = input.nstep;
  loop.primary = input.primary;
  loop.secondary = input.secondary;
  loop.echo_source = true;
  const PhaseTime::time_point loop_start = PhaseTime::now();
  const std::clock_t cpu_start = std::clock();
  auto written = RunTimeLoop(loop, &state, hooks);
  const double loop_seconds =
      std::chrono::duration<double>(PhaseTime::now() - loop_start).count();
  const double cpu_seconds =
      static_cast<double>(std::clock() - cpu_start) / CLOCKS_PER_SEC;
  if (!written) {
    return std::unexpected(written.error());
  }
  if (rank == 0) {
    std::printf(
        "计时: loop %.1f s (cpu %.1f) | prepare %.1f | potential %.1f | "
        "step %.1f | dynamo %.1f | write %.1f | halo %.1f\n",
        loop_seconds, cpu_seconds, phases.prepare, phases.potential,
        phases.step, phases.dynamo, phases.write, phases.halo);
  }
  RunSummary summary;
  summary.steps = input.nstep;
  summary.frames = written->size();
  if (input.nstep > 0 && !std::isfinite(sun.subsol_lat_deg)) {
    return std::unexpected("sunloc 的日下点纬度不是有限数");
  }
  return summary;
}

}  // namespace tiegcm
