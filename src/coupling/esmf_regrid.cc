#include "esmf_regrid.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ESMC.h"
#include "regrid.h"

namespace tiegcm {
namespace {

struct Slot {
  ESMC_Field field{};
  double* ptr = nullptr;
  int lb[3] = {};
  int n[3] = {};
  int rank = 0;
  bool live = false;

  void Destroy() {
    if (live) {
      ESMC_FieldDestroy(&field);
      live = false;
      ptr = nullptr;
    }
  }
};

struct GridHold {
  ESMC_Grid grid{};
  bool live = false;

  void Destroy() {
    if (live) {
      ESMC_GridDestroy(&grid);
      live = false;
    }
  }
};

// Any MPI_Init added by this library must be paired with MPI_Finalize at exit;
// otherwise prterun treats a normal return 0 as an abnormal termination.
// Untouched when the application initializes MPI itself (mpi_main/main.cc).
bool g_mpi_owned = false;

void FinalizeOwnedMpi() {
  if (g_mpi_owned) {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized == 0) {
      MPI_Finalize();
    }
  }
}

// Initialize ESMF only once via Fortran-side esmf_single_init (single-PET VM):
// C API ESMC_Initialize decomposes grids across the current VM, so under np>1
// each rank would not hold the full grid locally. Unit tests without mpi_main
// under mpirun do not call MPI_Init themselves, so ensure it here; otherwise
// MPI_Initialized would be false in the wrapper, ESMF would build a VM over
// the whole MPI world, and the grid would still be split.
extern "C" void esmf_single_init();

int EnsureEsf() {
  static const int rc = [] {
    int mpi_on = 0;
    MPI_Initialized(&mpi_on);
    if (mpi_on == 0) {
      MPI_Init(nullptr, nullptr);
      g_mpi_owned = true;
      std::atexit(FinalizeOwnedMpi);
    }
    esmf_single_init();
    return 0;
  }();
  return rc;
}

std::string Rc(const char* what, int rc) {
  return std::string(what) + " 失败，ESMF rc=" + std::to_string(rc);
}

// Non-periodic grid: used for destination rectangles (a longitude slice is not a full circle; see esmf_regrid.h).
ESMC_Grid MakePlainGrid(int ni, int nj, int* rc) {
  int max_index[2] = {ni, nj};
  ESMC_InterArrayInt max_arg;
  ESMC_InterArrayIntSet(&max_arg, max_index, 2);
  auto index = ESMC_INDEX_GLOBAL;
  auto coords = ESMC_COORDSYS_SPH_DEG;
  auto kind = ESMC_TYPEKIND_R8;
  return ESMC_GridCreateNoPeriDim(&max_arg, &coords, &kind, &index, rc);
}

ESMC_Grid MakePeriodicGrid(int ni, int nj, int* rc) {
  int max_index[2] = {ni, nj};
  ESMC_InterArrayInt max_arg;
  ESMC_InterArrayIntSet(&max_arg, max_index, 2);
  auto index = ESMC_INDEX_GLOBAL;
  auto coords = ESMC_COORDSYS_SPH_DEG;
  auto kind = ESMC_TYPEKIND_R8;
  return ESMC_GridCreate1PeriDim(&max_arg, nullptr, nullptr, nullptr, &coords,
                                 &kind, &index, rc);
}

bool FillCoords(ESMC_Grid grid, int ni, int nj, const double* lon,
                const double* lat, bool separable) {
  int de = 0;
  int rc = 0;
  int lb[3] = {};
  int ub[3] = {};
  auto* x = static_cast<double*>(
      ESMC_GridGetCoord(grid, 1, ESMC_STAGGERLOC_CENTER, &de, lb, ub, &rc));
  if (rc != 0 || x == nullptr) {
    return false;
  }
  const int si = ub[0] - lb[0] + 1;
  const int sj = ub[1] - lb[1] + 1;
  auto* y = static_cast<double*>(
      ESMC_GridGetCoord(grid, 2, ESMC_STAGGERLOC_CENTER, &de, lb, ub, &rc));
  if (rc != 0 || y == nullptr || si != ni || sj != nj ||
      ub[0] - lb[0] + 1 != ni || ub[1] - lb[1] + 1 != nj) {
    return false;
  }
  for (int j = 0; j < nj; ++j) {
    for (int i = 0; i < ni; ++i) {
      const int at = i + si * j;
      if (separable) {
        x[at] = lon[i];
        y[at] = lat[j];
      } else {
        const std::size_t src = static_cast<std::size_t>(j) * ni + i;
        x[at] = lon[src];
        y[at] = lat[src];
      }
    }
  }
  return true;
}

bool MakeSlot(ESMC_Grid grid, int nk, const char* name, Slot* slot) {
  int rc = 0;
  int lower[1] = {1};
  int upper[1] = {nk};
  ESMC_InterArrayInt lo;
  ESMC_InterArrayInt hi;
  ESMC_InterArrayInt* lo_ptr = nullptr;
  ESMC_InterArrayInt* hi_ptr = nullptr;
  if (nk > 0) {
    ESMC_InterArrayIntSet(&lo, lower, 1);
    ESMC_InterArrayIntSet(&hi, upper, 1);
    lo_ptr = &lo;
    hi_ptr = &hi;
  }
  slot->field = ESMC_FieldCreateGridTypeKind(grid, ESMC_TYPEKIND_R8,
                                             ESMC_STAGGERLOC_CENTER, nullptr,
                                             lo_ptr, hi_ptr, name, &rc);
  if (rc != 0) {
    return false;
  }
  slot->live = true;
  slot->rank = nk > 0 ? 3 : 2;
  int ub[3] = {};
  rc = ESMC_FieldGetBounds(slot->field, nullptr, slot->lb, ub, slot->rank);
  if (rc != 0) {
    return false;
  }
  for (int d = 0; d < slot->rank; ++d) {
    slot->n[d] = ub[d] - slot->lb[d] + 1;
  }
  slot->ptr = static_cast<double*>(ESMC_FieldGetPtr(slot->field, 0, &rc));
  return rc == 0 && slot->ptr != nullptr;
}

// Zero an entire field's storage. Some destination grid points lie outside the
// source coverage (points on magnetic rows j=9 and j=93 whose geographic lat
// exceeds the source boundary ±88.75, as well as in the 3D fields). ESMF
// bilinear routing leaves them unwritten (unmappedaction=IGNORE), so those cells
// retain leftovers from previous uses of that ESMF field buffer. Measured
// without zeroing (doc 20 §6.71, row-wise bit hashes): the same geographic
// source data is bit-identical across all ranks and `MALLOC_PERTURB_` patterns,
// yet rows 9 and 93 of sini/be3/adota1 on the magnetic grid **differ across ranks**—
// each rank runs field-line integration on its own geometry copy and Allgathervs
// back to the global field, spreading 1–2 ULP diffs across the solve and
// amplifying to 1e-9 in POTEN. Zeroing before apply eliminates cross-rank
// discrepancies (0 differing rows measured). The remaining "24 points still differ
// by 1–2 ULPs across runs on the same rank" lies inside ESMF (zeroing before
// route creation does not fix it; see §6.71) and is outside this layer's control.
void Clear(const Slot& slot) {
  const std::size_t count =
      static_cast<std::size_t>(slot.n[0]) *
      static_cast<std::size_t>(slot.n[1]) *
      static_cast<std::size_t>(slot.rank == 3 ? slot.n[2] : 1);
  std::fill_n(slot.ptr, count, 0.0);
}

int StoreRoute(const Slot& src, const Slot& dst, ESMC_RouteHandle* route) {
  auto method = ESMC_REGRIDMETHOD_BILINEAR;
  auto pole = ESMC_POLEMETHOD_ALLAVG;
  return ESMC_FieldRegridStore(
      src.field, dst.field, nullptr, nullptr, route, &method, &pole, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

void Load(const Slot& slot, std::span<const double> src) {
  const int ni = slot.n[0];
  const int nj = slot.n[1];
  const int nk = slot.rank == 3 ? slot.n[2] : 1;
  for (int k = 0; k < nk; ++k) {
    for (int j = 0; j < nj; ++j) {
      for (int i = 0; i < ni; ++i) {
        const std::size_t from =
            (static_cast<std::size_t>(j) * ni + i) * nk + k;
        std::size_t to = i + ni * j;
        if (slot.rank == 3) {
          to = i + ni * (j + nj * k);
        }
        slot.ptr[to] = src[from];
      }
    }
  }
}

void Store(const Slot& slot, std::span<double> dst, int j_skip) {
  const int ni = slot.n[0];
  const int nj = slot.n[1] - 2 * j_skip;
  const int nk = slot.rank == 3 ? slot.n[2] : 1;
  for (int k = 0; k < nk; ++k) {
    for (int j = 0; j < nj; ++j) {
      for (int i = 0; i < ni; ++i) {
        const int fj = j + j_skip;
        std::size_t from = i + ni * fj;
        if (slot.rank == 3) {
          from = i + ni * (fj + slot.n[1] * k);
        }
        dst[(static_cast<std::size_t>(j) * ni + i) * nk + k] = slot.ptr[from];
      }
    }
  }
}

int Run(const Slot& src, const Slot& dst, ESMC_RouteHandle route) {
  auto region = ESMC_REGION_TOTAL;
  // Zero the destination field first so unmapped points are deterministically 0.0
  // rather than leftovers from the previous call (see Clear's comment).
  Clear(dst);
  return ESMC_FieldRegrid(src.field, dst.field, route, &region);
}

// Run synthetic source fields along a (src -> dst) route and extract moments for
// each destination point via `point_of` (destination field layout is
// (j*n+i)*nk+k, so `point_of[q]` locates the q-th destination point of the map;
// values are identical across all nk levels, so k=0 is read). Source field kind:
// 0=constant, 1=col index, 2=row index, 3=col*row, 4/5=col index & cross moment
// under encoding b, 6=row^2, 7/8=col^2 under encodings a/b. Results are placed in
// `*parts` by kind (all nine must stay alive to feed WeightMoments, which holds spans).
bool RunMomentSet(const Slot& src, const Slot& dst, ESMC_RouteHandle route,
                  const std::vector<int>& point_of,
                  std::array<std::vector<double>, 9>* parts) {
  const int ni = src.n[0], nj = src.n[1];
  const int nk = src.rank == 3 ? src.n[2] : 1;
  std::vector<double> s(static_cast<std::size_t>(ni) * nj * nk);
  std::vector<double> d(static_cast<std::size_t>(dst.n[0]) * dst.n[1] * nk);
  for (int kind = 0; kind < 9; ++kind) {
    for (int j = 0; j < nj; ++j) {
      for (int i = 0; i < ni; ++i) {
        const int ie = (i + 1) % ni;
        double v = 1.0;
        switch (kind) {
          case 1:
            v = double(i);
            break;
          case 2:
            v = double(j);
            break;
          case 3:
            v = double(i) * j;
            break;
          case 4:
            v = double(ie);
            break;
          case 5:
            v = double(ie) * j;
            break;
          case 6:
            v = double(j) * j;
            break;
          case 7:
            v = double(i) * i;
            break;
          case 8:
            v = double(ie) * ie;
            break;
        }
        for (int k = 0; k < nk; ++k) {
          s[(static_cast<std::size_t>(j) * ni + i) * nk + k] = v;
        }
      }
    }
    Load(src, s);
    if (Run(src, dst, route) != 0) {
      return false;
    }
    Store(dst, d, 0);
    (*parts)[kind].resize(point_of.size());
    for (std::size_t q = 0; q < point_of.size(); ++q) {
      (*parts)[kind][q] = d[static_cast<std::size_t>(point_of[q]) * nk];
    }
  }
  return true;
}

// Nine moments -> WeightMoments (two column-index encodings: 1/3/7 use encoding a, 4/5/8 use encoding b).
WeightMoments MakeWeightMoments(
    const std::array<std::vector<double>, 9>& parts) {
  return WeightMoments{parts[0], parts[1], parts[4], parts[2], parts[3],
                       parts[5], parts[6], parts[7], parts[8]};
}

}  // namespace

struct EsmfDynamoRoutes {
  GridHold geo_src, mag_dst, mag_src, geo_dst;
  Slot geo3, mag3, mag_s3, geo_out3, geo2, mag2;
  ESMC_RouteHandle geo_to_mag{};
  ESMC_RouteHandle geo_to_mag_2d{};
  ESMC_RouteHandle mag_to_geo{};
  bool have_geo_to_mag = false;
  bool have_geo_to_mag_2d = false;
  bool have_mag_to_geo = false;
  int nlon = 0;
  int nlat = 0;
  int nmlev = 0;
  int nmlon = 0;
  int nmlat = 0;
  int nmlonp1 = 0;
  int out_nlon = 0;
  int out_nlat = 0;

  // Routes for destination rectangles, cached per rectangle (under np>1 each rank uses only its own tile).
  struct RectRoute {
    GridHold grid;
    Slot dst;
    ESMC_RouteHandle route{};
    bool live = false;
    RegridMap own;
    bool use_own = false;
    int i0 = 1;
    int i1 = 0;
    int j0 = 1;
    int j1 = 0;
    ~RectRoute() {
      if (live) {
        ESMC_FieldRegridRelease(&route);
      }
      dst.Destroy();
      grid.Destroy();
    }
  };
  std::vector<std::unique_ptr<RectRoute>> mag2geo_rects;
  // Own regrid maps for the two mag->geo routes (one global + one per rectangle):
  // both support and weights are inverted from the route, avoiding per-cell reverse
  // lookup on a curvilinear source grid. Enabled only when TIEGCM_OWN_REGRID=1 and
  // **every point** can be deduced (doc 20 §6.97).
  std::unique_ptr<RegridMap> own_mag2geo;
  bool use_own_mag2geo = false;
  // Geographic destination grid is a regular lat/lon grid: 1D out_nlon longitudes
  // and out_nlat+2 latitudes (first and last are the ±90 polar rows); 1-based model
  // row j maps to index j here—same convention as Store's j_skip=1.
  std::vector<double> out_lon_deg;
  std::vector<double> out_lat_pad;

  // Own bilinear map (`regrid.cc`): same grid and destination points as the ESMF
  // route, bypassing ESMF's field layout. Built once and reused for the whole run
  // (matching the route handle's lifetime).
  // Both geo->mag apply calls use this when TIEGCM_OWN_REGRID=1 (doc 20 §6.93).
  std::unique_ptr<RegridMap> own_geo2mag;
  // The five 2D fields (sini/be3/adota1/adota2/a1dta2) use a separate route handle.
  // Although weights depend only on horizontal geometry, invert a separate map from
  // that route rather than assuming the two routes yield identical numbers.
  std::unique_ptr<RegridMap> own_geo2mag_2d;
  bool use_own_geo2mag = false;

  ~EsmfDynamoRoutes() {
    if (have_geo_to_mag) {
      ESMC_FieldRegridRelease(&geo_to_mag);
    }
    if (have_geo_to_mag_2d) {
      ESMC_FieldRegridRelease(&geo_to_mag_2d);
    }
    if (have_mag_to_geo) {
      ESMC_FieldRegridRelease(&mag_to_geo);
    }
    geo3.Destroy();
    mag3.Destroy();
    mag_s3.Destroy();
    geo_out3.Destroy();
    geo2.Destroy();
    mag2.Destroy();
    geo_src.Destroy();
    mag_dst.Destroy();
    mag_src.Destroy();
    geo_dst.Destroy();
  }
};

// Defined later in this file.
static int ExtractOwnMagToGeo(const EsmfDynamoRoutes& routes, RegridMap* map);
static int ExtractOwnMagToGeoRect(const EsmfDynamoRoutes& routes,
                                  const EsmfDynamoRoutes::RectRoute& rr,
                                  RegridMap* map);

std::expected<std::shared_ptr<EsmfDynamoRoutes>, std::string>
OpenEsmfDynamoRoutes(const int nlon, const int nlat, const int nmlev,
                     const int nmlon, const int nmlat, const int out_nlon,
                     const int out_nlat,
                     const std::span<const double> geo_lon_deg,
                     const std::span<const double> geo_lat_deg,
                     const std::span<const double> mag_lon_deg,
                     const std::span<const double> mag_lat_deg,
                     const std::span<const double> dest_lon_deg,
                     const std::span<const double> dest_lat_deg) {
  if (const int rc = EnsureEsf(); rc != 0) {
    return std::unexpected(Rc("ESMF_Initialize", rc));
  }
  const int nmlonp1 = nmlon + 1;
  const std::size_t nmag =
      static_cast<std::size_t>(nmlonp1) * static_cast<std::size_t>(nmlat);
  const std::size_t nout =
      static_cast<std::size_t>(out_nlon) * static_cast<std::size_t>(out_nlat);
  if (nlon < 2 || nlat < 2 || nmlev < 1 || nmlon < 2 || nmlat < 2 ||
      out_nlon < 2 || out_nlat < 2 ||
      geo_lon_deg.size() != static_cast<std::size_t>(nlon) ||
      geo_lat_deg.size() != static_cast<std::size_t>(nlat) ||
      mag_lon_deg.size() != nmag || mag_lat_deg.size() != nmag ||
      dest_lon_deg.size() != nout || dest_lat_deg.size() != nout) {
    return std::unexpected("OpenEsmfDynamoRoutes: 网格尺寸不符");
  }
  for (int j = 0; j < out_nlat; ++j) {
    for (int i = 0; i < out_nlon; ++i) {
      const std::size_t at = static_cast<std::size_t>(j) * out_nlon + i;
      if (dest_lon_deg[at] != dest_lon_deg[i] ||
          dest_lat_deg[at] !=
              dest_lat_deg[static_cast<std::size_t>(j) * out_nlon]) {
        return std::unexpected(
            "OpenEsmfDynamoRoutes: 地理目的网格不是规则经纬网");
      }
    }
  }

  auto routes = std::make_shared<EsmfDynamoRoutes>();
  routes->nlon = nlon;
  routes->nlat = nlat;
  routes->nmlev = nmlev;
  routes->nmlon = nmlon;
  routes->nmlat = nmlat;
  routes->nmlonp1 = nmlonp1;
  routes->out_nlon = out_nlon;
  routes->out_nlat = out_nlat;
  // Save destination grid coordinates so OpenMagToGeoRect can build rectangular subgrids.
  routes->out_lon_deg.assign(dest_lon_deg.begin(), dest_lon_deg.end());
  routes->out_lat_pad.assign(static_cast<std::size_t>(out_nlat) + 2, 0.0);
  routes->out_lat_pad.front() = -90.0;
  routes->out_lat_pad.back() = 90.0;
  for (int j = 0; j < out_nlat; ++j) {
    routes->out_lat_pad[static_cast<std::size_t>(j) + 1] =
        dest_lat_deg[static_cast<std::size_t>(j) * out_nlon];
  }

  int rc = 0;
  routes->geo_src.grid = MakePeriodicGrid(nlon, nlat, &rc);
  if (rc != 0) {
    return std::unexpected(Rc("地理源网格", rc));
  }
  routes->geo_src.live = true;
  routes->mag_dst.grid = MakePeriodicGrid(nmlonp1, nmlat, &rc);
  if (rc != 0) {
    return std::unexpected(Rc("磁目的网格", rc));
  }
  routes->mag_dst.live = true;
  routes->mag_src.grid = MakePeriodicGrid(nmlon, nmlat, &rc);
  if (rc != 0) {
    return std::unexpected(Rc("磁源网格", rc));
  }
  routes->mag_src.live = true;
  routes->geo_dst.grid = MakePeriodicGrid(out_nlon, out_nlat + 2, &rc);
  if (rc != 0) {
    return std::unexpected(Rc("地理目的网格", rc));
  }
  routes->geo_dst.live = true;

  rc = ESMC_GridAddCoord(routes->geo_src.grid, ESMC_STAGGERLOC_CENTER);
  rc |= ESMC_GridAddCoord(routes->mag_dst.grid, ESMC_STAGGERLOC_CENTER);
  rc |= ESMC_GridAddCoord(routes->mag_src.grid, ESMC_STAGGERLOC_CENTER);
  rc |= ESMC_GridAddCoord(routes->geo_dst.grid, ESMC_STAGGERLOC_CENTER);
  if (rc != 0) {
    return std::unexpected(Rc("GridAddCoord", rc));
  }
  if (!FillCoords(routes->geo_src.grid, nlon, nlat, geo_lon_deg.data(),
                  geo_lat_deg.data(), true) ||
      !FillCoords(routes->mag_dst.grid, nmlonp1, nmlat, mag_lon_deg.data(),
                  mag_lat_deg.data(), false)) {
    return std::unexpected("OpenEsmfDynamoRoutes: 写坐标失败");
  }
  std::vector<double> src_lon(static_cast<std::size_t>(nmlon) * nmlat);
  std::vector<double> src_lat(src_lon.size());
  for (int j = 0; j < nmlat; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      const std::size_t from = static_cast<std::size_t>(j) * nmlonp1 + i;
      const std::size_t to = static_cast<std::size_t>(j) * nmlon + i;
      src_lon[to] = mag_lon_deg[from];
      src_lat[to] = mag_lat_deg[from];
    }
  }
  if (!FillCoords(routes->mag_src.grid, nmlon, nmlat, src_lon.data(),
                  src_lat.data(), false)) {
    return std::unexpected("OpenEsmfDynamoRoutes: 写磁源坐标失败");
  }
  std::vector<double> dest_lon(out_nlon);
  std::vector<double> dest_lat(static_cast<std::size_t>(out_nlat) + 2);
  for (int i = 0; i < out_nlon; ++i) {
    dest_lon[i] = dest_lon_deg[i];
  }
  dest_lat[0] = -90.0;
  dest_lat[static_cast<std::size_t>(out_nlat) + 1] = 90.0;
  for (int j = 0; j < out_nlat; ++j) {
    dest_lat[j + 1] = dest_lat_deg[static_cast<std::size_t>(j) * out_nlon];
  }
  if (!FillCoords(routes->geo_dst.grid, out_nlon, out_nlat + 2, dest_lon.data(),
                  dest_lat.data(), true)) {
    return std::unexpected("OpenEsmfDynamoRoutes: 写地理目的坐标失败");
  }

  if (!MakeSlot(routes->geo_src.grid, nmlev, "geo3", &routes->geo3) ||
      !MakeSlot(routes->mag_dst.grid, nmlev, "mag3", &routes->mag3) ||
      !MakeSlot(routes->mag_src.grid, nmlev, "mags3", &routes->mag_s3) ||
      !MakeSlot(routes->geo_dst.grid, nmlev, "geod3", &routes->geo_out3) ||
      !MakeSlot(routes->geo_src.grid, 0, "geo2", &routes->geo2) ||
      !MakeSlot(routes->mag_dst.grid, 0, "mag2", &routes->mag2)) {
    return std::unexpected("OpenEsmfDynamoRoutes: 创建场失败");
  }
  rc = StoreRoute(routes->geo3, routes->mag3, &routes->geo_to_mag);
  if (rc != 0) {
    return std::unexpected(Rc("geo2mag", rc));
  }
  routes->have_geo_to_mag = true;
  rc = StoreRoute(routes->geo2, routes->mag2, &routes->geo_to_mag_2d);
  if (rc != 0) {
    return std::unexpected(Rc("geo2mag 二维", rc));
  }
  routes->have_geo_to_mag_2d = true;
  rc = StoreRoute(routes->mag_s3, routes->geo_out3, &routes->mag_to_geo);
  if (rc != 0) {
    return std::unexpected(Rc("mag2geo", rc));
  }
  routes->have_mag_to_geo = true;

  // Enabled by default: both geo->mag and global mag->geo use own maps (weights
  // inverted from routes; see §6.96/§6.97). `TIEGCM_OWN_REGRID=0` falls back to
  // ESMF apply for A/B comparison.
  const bool want_own = [&] {
    const char* e = std::getenv("TIEGCM_OWN_REGRID");
    return e == nullptr || e[0] != '0';
  }();

  if (want_own) {
    std::vector<double> g2lon(static_cast<std::size_t>(nlon) * nlat);
    std::vector<double> g2lat(g2lon.size());
    for (int j = 0; j < nlat; ++j) {
      for (int i = 0; i < nlon; ++i) {
        g2lon[static_cast<std::size_t>(j) * nlon + i] = geo_lon_deg[i];
        g2lat[static_cast<std::size_t>(j) * nlon + i] = geo_lat_deg[j];
      }
    }
    routes->own_geo2mag = std::make_unique<RegridMap>(
        BuildBilinearMap(nlon, nlat, g2lon, g2lat, mag_lon_deg, mag_lat_deg));
    routes->own_geo2mag->dst_nlon = nmlonp1;
    // ESMF bilinear weights are determined by destination **cell** (unfudge uses
    // the four corners of the destination cell); our analytic point-lookup rules
    // cannot reproduce the seam column (doc 20 §6.96), so invert the four weights
    // directly from the route.
    const auto t0 = std::chrono::steady_clock::now();
    EsmfExtractOwnWeights(*routes, routes->own_geo2mag.get());
    routes->own_geo2mag_2d = std::make_unique<RegridMap>(
        BuildBilinearMap(nlon, nlat, g2lon, g2lat, mag_lon_deg, mag_lat_deg));
    EsmfExtractOwnWeights2d(*routes, routes->own_geo2mag_2d.get());
    routes->use_own_geo2mag = true;

    auto m2g = std::make_unique<RegridMap>();
    m2g->src_nlon = nmlon;
    m2g->src_nlat = nmlat;
    m2g->n_dst = out_nlon * out_nlat;
    m2g->dst_nlon = out_nlon;  // ApplyRegridRect indexes destination points using this row stride
    const int m2g_bad = ExtractOwnMagToGeo(*routes, m2g.get());
    const double secs = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count() /
                        1e6;
    if (m2g_bad == 0) {
      routes->own_mag2geo = std::move(m2g);
      routes->use_own_mag2geo = true;
    } else {  // Fall back the whole route to ESMF if any point's support cannot be deduced; never use a half-valid map
      std::fprintf(stderr,
                   "[regrid] 磁→地理整球有 %d 个点推不出支撑集，退回 ESMF\n",
                   m2g_bad);
    }
    if (const char* d = std::getenv("TIEGCM_REGRID_CHECK");
        d != nullptr && d[0] == '1') {
      std::fprintf(stderr,
                   "[regrid] 磁→地理整球：点数 %d，推不出支撑集 %d，启用 %d；"
                   "两条路由的反解共用 %.3f 秒\n",
                   out_nlon * out_nlat, m2g_bad,
                   routes->use_own_mag2geo ? 1 : 0, secs);
    }
  }
  return routes;
}

// Invert the four bilinear weights per destination point from the geo->mag route
// into map, returning the count of succeeded points (paired with AttachEsmfWeights
// in regrid.h). Nine full-field applies at init (~0.06 s) avoid calling ESMF on
// every runtime step.
int EsmfExtractOwnWeights(const EsmfDynamoRoutes& routes, RegridMap* map) {
  const std::size_t n_pts =
      static_cast<std::size_t>(routes.nmlonp1) * routes.nmlat;
  std::vector<int> point_of(n_pts);
  for (std::size_t q = 0; q < n_pts; ++q) point_of[q] = int(q);
  std::array<std::vector<double>, 9> parts;
  if (!RunMomentSet(routes.geo3, routes.mag3, routes.geo_to_mag, point_of,
                    &parts)) {
    return 0;
  }
  return AttachEsmfWeights(map, MakeWeightMoments(parts));
}

// Own map for the two mag->geo routes: since the source is a curvilinear grid with
// no analytic lookup formula, deduce the support from moments as well
// (DeriveEsmfSupport). `point_of` maps each destination point index in the map to
// its index in the route's destination field—the global route skips the ±90 polar
// rows, while the rectangular route is the identity. Disabled if any point fails
// deduction (returns failure count for the caller to decide).
static int ExtractOwnMagToGeo(const EsmfDynamoRoutes& routes, RegridMap* map) {
  const int nlon = routes.out_nlon, nlat = routes.out_nlat;
  std::vector<int> point_of(static_cast<std::size_t>(nlon) * nlat);
  for (int j = 0; j < nlat; ++j) {
    for (int i = 0; i < nlon; ++i) {
      point_of[static_cast<std::size_t>(j) * nlon + i] =
          (j + 1) * nlon + i;  // First row of destination field is the -90 polar row
    }
  }
  std::array<std::vector<double>, 9> parts;
  if (!RunMomentSet(routes.mag_s3, routes.geo_out3, routes.mag_to_geo, point_of,
                    &parts)) {
    return -1;
  }
  return DeriveEsmfSupport(map, MakeWeightMoments(parts));
}

static int ExtractOwnMagToGeoRect(const EsmfDynamoRoutes& routes,
                                  const EsmfDynamoRoutes::RectRoute& rr,
                                  RegridMap* map) {
  const int ni = rr.i1 - rr.i0 + 1, nj = rr.j1 - rr.j0 + 1;
  std::vector<int> point_of(static_cast<std::size_t>(ni) * nj);
  for (int q = 0; q < ni * nj; ++q) point_of[q] = q;
  std::array<std::vector<double>, 9> parts;
  if (!RunMomentSet(routes.mag_s3, rr.dst, rr.route, point_of, &parts)) {
    return -1;
  }
  return DeriveEsmfSupport(map, MakeWeightMoments(parts));
}

// Weight inversion for the 2D route (geo2 -> mag2): same synthetic source fields as 3D, just without levels.
int EsmfExtractOwnWeights2d(const EsmfDynamoRoutes& routes, RegridMap* map) {
  const std::size_t n_pts =
      static_cast<std::size_t>(routes.nmlonp1) * routes.nmlat;
  std::vector<int> point_of(n_pts);
  for (std::size_t q = 0; q < n_pts; ++q) point_of[q] = int(q);
  std::array<std::vector<double>, 9> parts;
  if (!RunMomentSet(routes.geo2, routes.mag2, routes.geo_to_mag_2d, point_of,
                    &parts)) {
    return 0;
  }
  return AttachEsmfWeights(map, MakeWeightMoments(parts));
}

// Temporarily toggle whether the two apply paths use own maps, returning the
// previous state. Comparison tools need ESMF's apply as reference since own maps
// are now the default.
bool EsmfSetUseOwn(EsmfDynamoRoutes& routes, bool use_own) {
  const bool before = routes.use_own_geo2mag;
  routes.use_own_geo2mag = use_own;
  routes.use_own_mag2geo = use_own;
  for (const auto& r : routes.mag2geo_rects) {
    r->use_own = use_own;
  }
  return before;
}

const RegridMap* EsmfOwnGeoToMag(const EsmfDynamoRoutes& routes) {
  if (!routes.use_own_geo2mag || routes.own_geo2mag == nullptr) {
    return nullptr;
  }
  return routes.own_geo2mag.get();
}

void EsmfGeoToMag(const EsmfDynamoRoutes& routes, const int nlev,
                  const std::span<const double> src,
                  const std::span<double> dst) {
  const std::size_t nsrc = static_cast<std::size_t>(routes.nlon) *
                           static_cast<std::size_t>(routes.nlat) * nlev;
  const std::size_t ndst = static_cast<std::size_t>(routes.nmlonp1) *
                           static_cast<std::size_t>(routes.nmlat) * nlev;
  if (nlev != routes.nmlev || src.size() != nsrc || dst.size() != ndst) {
    return;
  }
  if (routes.use_own_geo2mag) {
    ApplyRegrid(*routes.own_geo2mag, nlev, src, dst);
    return;
  }
  Load(routes.geo3, src);
  if (const int rc = Run(routes.geo3, routes.mag3, routes.geo_to_mag);
      rc != 0) {
    throw std::runtime_error(Rc("geo2mag FieldRegrid", rc));
  }
  Store(routes.mag3, dst, 0);
}

void EsmfGeoToMag2d(const EsmfDynamoRoutes& routes,
                    const std::span<const double> src,
                    const std::span<double> dst) {
  const std::size_t nsrc = static_cast<std::size_t>(routes.nlon) * routes.nlat;
  const std::size_t ndst =
      static_cast<std::size_t>(routes.nmlonp1) * routes.nmlat;
  if (src.size() != nsrc || dst.size() != ndst) {
    return;
  }
  if (routes.use_own_geo2mag && routes.own_geo2mag_2d) {
    ApplyRegrid(*routes.own_geo2mag_2d, 1, src, dst);
    return;
  }
  Load(routes.geo2, src);
  if (const int rc = Run(routes.geo2, routes.mag2, routes.geo_to_mag_2d);
      rc != 0) {
    throw std::runtime_error(Rc("geo2mag 二维 FieldRegrid", rc));
  }
  Store(routes.mag2, dst, 0);
}

void EsmfMagToGeo(const EsmfDynamoRoutes& routes, const int nlev,
                  const std::span<const double> src,
                  const std::span<double> dst) {
  const std::size_t nsrc = static_cast<std::size_t>(routes.nmlon) *
                           static_cast<std::size_t>(routes.nmlat) * nlev;
  const std::size_t ndst = static_cast<std::size_t>(routes.out_nlon) *
                           static_cast<std::size_t>(routes.out_nlat) * nlev;
  if (nlev != routes.nmlev || src.size() != nsrc || dst.size() != ndst) {
    return;
  }
  if (routes.use_own_mag2geo) {
    ApplyRegrid(*routes.own_mag2geo, nlev, src, dst);
    return;
  }
  Load(routes.mag_s3, src);
  if (const int rc = Run(routes.mag_s3, routes.geo_out3, routes.mag_to_geo);
      rc != 0) {
    throw std::runtime_error(Rc("mag2geo FieldRegrid", rc));
  }
  Store(routes.geo_out3, dst, 1);
}

std::expected<void, std::string> OpenMagToGeoRect(EsmfDynamoRoutes& routes,
                                                  const int i0, const int i1,
                                                  const int j0, const int j1) {
  const int ni = i1 - i0 + 1;
  const int nj = j1 - j0 + 1;
  if (ni <= 0 || nj <= 0 || i0 < 1 || j0 < 1 || i1 > routes.out_nlon ||
      j1 > routes.out_nlat) {
    return std::unexpected("OpenMagToGeoRect: 矩形越界");
  }
  for (const auto& r : routes.mag2geo_rects) {
    if (r->i0 == i0 && r->i1 == i1 && r->j0 == j0 && r->j1 == j1) {
      return {};
    }
  }
  auto rr = std::make_unique<EsmfDynamoRoutes::RectRoute>();
  int rc = 0;
  rr->grid.grid = MakePlainGrid(ni, nj, &rc);
  if (rc != 0) {
    return std::unexpected(Rc("矩形目的网格", rc));
  }
  rr->grid.live = true;
  rc = ESMC_GridAddCoord(rr->grid.grid, ESMC_STAGGERLOC_CENTER);
  if (rc != 0) {
    return std::unexpected(Rc("GridAddCoord 矩形", rc));
  }
  // Take longitudes i0..i1 and padded latitudes j0..j1; both slices are contiguous, so pass pointer offsets directly.
  if (!FillCoords(rr->grid.grid, ni, nj,
                  routes.out_lon_deg.data() + static_cast<std::size_t>(i0 - 1),
                  routes.out_lat_pad.data() + static_cast<std::size_t>(j0),
                  true)) {
    return std::unexpected("OpenMagToGeoRect: 写矩形坐标失败");
  }
  if (!MakeSlot(rr->grid.grid, routes.nmlev, "mag2geo_rect", &rr->dst)) {
    return std::unexpected("OpenMagToGeoRect: 建矩形目的场失败");
  }
  rc = StoreRoute(routes.mag_s3, rr->dst, &rr->route);
  if (rc != 0) {
    return std::unexpected(Rc("mag2geo 矩形路由", rc));
  }
  rr->live = true;
  rr->i0 = i0;
  rr->i1 = i1;
  rr->j0 = j0;
  rr->j1 = j1;
  const char* own_env = std::getenv("TIEGCM_OWN_REGRID");
  if (own_env == nullptr || own_env[0] != '0') {
    rr->own.src_nlon = routes.nmlon;
    rr->own.src_nlat = routes.nmlat;
    rr->own.n_dst = ni * nj;
    const int bad = ExtractOwnMagToGeoRect(routes, *rr, &rr->own);
    rr->use_own = (bad == 0);
    if (const char* d = std::getenv("TIEGCM_REGRID_CHECK");
        d != nullptr && d[0] == '1') {
      std::fprintf(
          stderr,
          "[regrid] 磁→地理矩形 (%d..%d, %d..%d)：点数 %d，推不出支撑集 "
          "%d，启用 %d\n",
          i0, i1, j0, j1, ni * nj, bad, rr->use_own ? 1 : 0);
    }
  }
  routes.mag2geo_rects.push_back(std::move(rr));
  return {};
}

std::optional<std::pair<int, int>> EsmfMagToGeoRectSourceRows(
    EsmfDynamoRoutes& routes, const int i0, const int i1, const int j0,
    const int j1) {
  if (routes.use_own_mag2geo && routes.own_mag2geo != nullptr && i0 >= 1 &&
      j0 >= 1 && i1 <= routes.out_nlon && j1 <= routes.out_nlat) {
    const RegridMap& own = *routes.own_mag2geo;
    int lo = routes.nmlat;
    int hi = -1;
    for (int j = j0; j <= j1; ++j) {
      const int row_base = (j - 1) * routes.out_nlon;
      for (int i = i0; i <= i1; ++i) {
        const std::size_t d = static_cast<std::size_t>(row_base + (i - 1));
        const int js = own.j0[d];
        lo = std::min(lo, js);
        hi = std::max(hi, std::min(js + 1, routes.nmlat - 1));
        const int pole = own.pole_row[d];
        if (pole >= 0) {
          lo = std::min(lo, pole);
          hi = std::max(hi, pole);
        }
      }
    }
    if (hi < lo) {
      return std::nullopt;
    }
    lo = std::max(lo - 2, 0);
    hi = std::min(hi + 2, routes.nmlat - 1);
    return std::make_pair(lo + 1, hi + 1);
  }
  if (auto opened = OpenMagToGeoRect(routes, i0, i1, j0, j1); !opened) {
    return std::nullopt;
  }
  const EsmfDynamoRoutes::RectRoute* rr = nullptr;
  for (const auto& r : routes.mag2geo_rects) {
    if (r->i0 == i0 && r->i1 == i1 && r->j0 == j0 && r->j1 == j1) {
      rr = r.get();
      break;
    }
  }
  if (rr == nullptr || !rr->use_own) {
    return std::nullopt;
  }
  // Support of the own map (0-based): each destination point reads
  // (i0,j0)/(i1,j0)/(i1,j1)/(i0,j1) with j1=min(j0+1,nlat-1), plus the entire
  // source latitude circle pole_row when pole_row>=0. Envelope takes the row-wise
  // union with ±2 row padding (matching ESMF edge cells/seam), clamped to [1,nmlat]
  // then converted to 1-based.
  int lo = routes.nmlat;
  int hi = -1;
  for (int q = 0; q < rr->own.n_dst; ++q) {
    const int j = rr->own.j0[static_cast<std::size_t>(q)];
    lo = std::min(lo, j);
    hi = std::max(hi, std::min(j + 1, routes.nmlat - 1));
    const int pole = rr->own.pole_row[static_cast<std::size_t>(q)];
    if (pole >= 0) {
      lo = std::min(lo, pole);
      hi = std::max(hi, pole);
    }
  }
  if (hi < lo) {
    return std::nullopt;
  }
  lo = std::max(lo - 2, 0);
  hi = std::min(hi + 2, routes.nmlat - 1);
  return std::make_pair(lo + 1, hi + 1);
}

// See header comment: own-map path goes through ApplyRegridRect (computing only the
// rectangle and only requested levels); ESMF reference path keeps the original
// "strip periodic column -> global apply -> slice levels".
void EsmfMagToGeoRectFromPadded(const EsmfDynamoRoutes& routes, const int i0,
                                const int i1, const int j0, const int j1,
                                const int k_first, const int nlev_out,
                                const std::span<const double> padded_src,
                                const std::span<double> dst) {
  const int nmlon = routes.nmlon, nmlonp1 = routes.nmlonp1;
  const int nmlat = routes.nmlat, nmlev = routes.nmlev;
  const int ni = i1 - i0 + 1, nj = j1 - j0 + 1;
  const std::size_t npad = static_cast<std::size_t>(nmlonp1) * nmlat * nmlev;
  if (ni <= 0 || nj <= 0 || nlev_out <= 0 || k_first < 0 ||
      k_first + nlev_out > nmlev || padded_src.size() != npad ||
      dst.size() != static_cast<std::size_t>(ni) * nj * nlev_out) {
    return;
  }
  if (routes.use_own_mag2geo) {
    ApplyRegridRect(*routes.own_mag2geo, nmlonp1, nmlev, k_first, nlev_out, i0,
                    i1, j0, j1, padded_src, dst);
    return;
  }
  std::vector<double> compact(static_cast<std::size_t>(nmlon) * nmlat * nmlev);
  for (int j = 0; j < nmlat; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      for (int k = 0; k < nmlev; ++k) {
        compact[(static_cast<std::size_t>(j) * nmlon + i) * nmlev + k] =
            padded_src[(static_cast<std::size_t>(j) * nmlonp1 + i) * nmlev + k];
      }
    }
  }
  std::vector<double> full(static_cast<std::size_t>(routes.out_nlon) *
                           routes.out_nlat * nmlev);
  EsmfMagToGeo(routes, nmlev, compact, full);
  for (int j = j0; j <= j1; ++j) {
    for (int i = i0; i <= i1; ++i) {
      const std::size_t from =
          (static_cast<std::size_t>(j - 1) * routes.out_nlon + (i - 1)) * nmlev;
      const std::size_t to =
          (static_cast<std::size_t>(j - j0) * ni + (i - i0)) * nlev_out;
      for (int k = 0; k < nlev_out; ++k) {
        dst[to + k] = full[from + k_first + k];
      }
    }
  }
}

void EsmfMagToGeoRectBatchFromPadded(const EsmfDynamoRoutes& routes,
                                     const int i0, const int i1, const int j0,
                                     const int j1, const int k_first,
                                     const int nlev_out, const int nfields,
                                     const double* const* srcs,
                                     double* const* dsts) {
  const int nmlonp1 = routes.nmlonp1, nmlev = routes.nmlev;
  const int ni = i1 - i0 + 1, nj = j1 - j0 + 1;
  if (ni <= 0 || nj <= 0 || nlev_out <= 0 || k_first < 0 ||
      k_first + nlev_out > nmlev || nfields <= 0) {
    return;
  }
  if (routes.use_own_mag2geo) {
    ApplyRegridRectBatch(*routes.own_mag2geo, nmlonp1, nmlev, k_first, nlev_out,
                         i0, i1, j0, j1, nfields, srcs, dsts);
    return;
  }
  const std::size_t npad =
      static_cast<std::size_t>(nmlonp1) * routes.nmlat * nmlev;
  const std::size_t ndst = static_cast<std::size_t>(ni) * nj * nlev_out;
  for (int f = 0; f < nfields; ++f) {
    EsmfMagToGeoRectFromPadded(routes, i0, i1, j0, j1, k_first, nlev_out,
                               std::span<const double>(srcs[f], npad),
                               std::span<double>(dsts[f], ndst));
  }
}

void EsmfMagToGeo2dBatchFromMag(const EsmfDynamoRoutes& routes, const int i0,
                                const int i1, const int j0, const int j1,
                                const int nfields, const double* const* srcs,
                                double* const* dsts) {
  const int nmlonp1 = routes.nmlonp1, nmlat = routes.nmlat,
            nmlev = routes.nmlev;
  const int ni = i1 - i0 + 1, nj = j1 - j0 + 1;
  if (ni <= 0 || nj <= 0 || nmlev < 1 || nfields <= 0) {
    return;
  }
  if (routes.use_own_mag2geo) {
    ApplyRegridRectBatch(*routes.own_mag2geo, nmlonp1, 1, 0, 1, i0, i1, j0, j1,
                         nfields, srcs, dsts);
    return;
  }
  const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * nmlat;
  const std::size_t ndst = static_cast<std::size_t>(ni) * nj;
  std::vector<double> padded(n2 * static_cast<std::size_t>(nmlev), 0.0);
  for (int f = 0; f < nfields; ++f) {
    for (std::size_t h = 0; h < n2; ++h) {
      padded[h * static_cast<std::size_t>(nmlev)] = srcs[f][h];
    }
    EsmfMagToGeoRectFromPadded(routes, i0, i1, j0, j1, 0, 1, padded,
                               std::span<double>(dsts[f], ndst));
  }
}

void EsmfMagToGeoRect(const EsmfDynamoRoutes& routes, const int i0,
                      const int i1, const int j0, const int j1, const int nlev,
                      std::span<const double> src, std::span<double> dst) {
  const auto* rr = [&]() -> const EsmfDynamoRoutes::RectRoute* {
    for (const auto& r : routes.mag2geo_rects) {
      if (r->i0 == i0 && r->i1 == i1 && r->j0 == j0 && r->j1 == j1) {
        return r.get();
      }
    }
    return nullptr;
  }();
  if (rr == nullptr || nlev != routes.nmlev) {
    throw std::runtime_error("EsmfMagToGeoRect: 这块矩形还没建路由");
  }
  const std::size_t nsrc = static_cast<std::size_t>(routes.nmlon) *
                           static_cast<std::size_t>(routes.nmlat) *
                           static_cast<std::size_t>(nlev);
  const std::size_t ndst = static_cast<std::size_t>(rr->dst.n[0]) *
                           static_cast<std::size_t>(rr->dst.n[1]) *
                           static_cast<std::size_t>(nlev);
  if (src.size() != nsrc || dst.size() != ndst) {
    return;
  }
  if (rr->use_own) {
    ApplyRegrid(rr->own, nlev, src, dst);
    return;
  }
  Load(routes.mag_s3, src);
  if (const int rc = Run(routes.mag_s3, rr->dst, rr->route); rc != 0) {
    throw std::runtime_error(Rc("mag2geo 矩形 FieldRegrid", rc));
  }
  Store(rr->dst, dst, 0);
}

}  // namespace tiegcm
