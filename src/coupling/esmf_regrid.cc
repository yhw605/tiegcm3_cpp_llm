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

// 库自己补的 MPI_Init 要在退出时配对 MPI_Finalize，否则 prterun 把正常的
// return 0 判成进程异常退出。应用自己初始化 MPI 时（mpi_main/main.cc）不碰它。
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

// ESMF 只初始化一次。初始化在 fortran 侧的 esmf_single_init（单 PET VM）：
// C 接口的 ESMC_Initialize 会按当前 VM 切分网格，np>1 时本地就不是整网格。
// 无 mpi_main 的单测在 mpirun 下不会自己 MPI_Init，这里先补上，否则包装里
// MPI_Initialized 为假、ESMF 会拿整个 MPI 世界建 VM，网格又被切开。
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

// 无周期维的网格：目的侧矩形用它（一段经度不是整圈，见 esmf_regrid.h 的说明）。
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

// 把一整块 field 存储清成 0。目的网格上有些点落在源覆盖范围之外（磁网格 j=9 与
// j=93 两行里地理纬越过源边界 ±88.75 的点，三维那几场同样有），ESMF 双线性路由对
// 它们的语义是「不写」（unmappedaction=IGNORE），于是这些格子保留的是 ESMF 那块
// field 内存的上一次残留。不清零时实测（20 号 §6.71，逐行位哈希）：同一份地理源数据
// 在各 rank、各 `MALLOC_PERTURB_` 图案下逐位相同，但磁网格上 sini/be3/adota1 的第
// 9、93 行**跨 rank 不一致**——每个 rank 用自己的那份几何跑场线积分，再把结果
// Allgatherv 拼回全局，于是 1–2 位的差别被摊到整个求解上，放大成 POTEN 的 1e-9。
// apply 之前清零，跨 rank 的不一致归零（实测 0 行）。剩下的「同一 rank 跨运行仍有
// 24 个点差 1–2 位」在 ESMF 内部（建路由前同样清零并不解决，见 §6.71），本层管不到。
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
  // 目的场先清零，未映射点才是确定的 0.0 而不是上一场的残留（见 Clear 的注释）。
  Clear(dst);
  return ESMC_FieldRegrid(src.field, dst.field, route, &region);
}

// 在一条 (src → dst) 路由上跑合成源场，按 `point_of` 取出每个目的点的矩（目的场是
// (j*n+i)*nk+k 的布局，`point_of[q]` 是地图第 q 个目的点在这套下标里的位置；nk 层上
// 的值相同，取 k=0）。源场的 kind：0=常场 1=列号 2=行号 3=列×行 4/5=编码 b 的列号与
// 交叉矩 6=行号平方 7/8=编码 a/b 的列号平方。结果按 kind 放进 `*parts`（九份都活着
// 才能喂 WeightMoments——它存的是 span）。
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

// 九份矩 → WeightMoments（列号两编码：1/3/7 是编码 a，4/5/8 是编码 b）。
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

  // 目的侧矩形的路由，按矩形缓存（np>1 的模型运行只用自己那一块）。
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
  // 磁→地理那两条路由的自有地图（整球一份 + 每块矩形一份）：支撑集与权重都是从路由
  // 反解出来的，源是曲线网格时不做逐个单元反查。TIEGCM_OWN_REGRID=1 且**每个点都推得
  // 出来**才启用（20 号 §6.97）。
  std::unique_ptr<RegridMap> own_mag2geo;
  bool use_own_mag2geo = false;
  // 地理目的网格是规则经纬网：经度一维存 out_nlon 个，纬度存 out_nlat+2 个（首尾是
  // ±90 两个极行），模型行号 j（1 起）↔ 这里下标 j——与 Store 的 j_skip=1 同一条约定。
  std::vector<double> out_lon_deg;
  std::vector<double> out_lat_pad;

  // 自有双线性地图（`regrid.cc`）：与 ESMF 的路由同一张网、同一目的点，只是不经过
  // ESMF 的 field 布局。开一次、复用整轮（与路由句柄同一口径）。
  // TIEGCM_OWN_REGRID=1 时 geo→mag 的两条 apply 走这里（20 号 §6.93）。
  std::unique_ptr<RegridMap> own_geo2mag;
  // 二维那五场（sini/be3/adota1/adota2/a1dta2）走的是另一条路由句柄。权重虽然只依赖
  // 水平几何，但既然是另一条路由，就按它自己反解一张，不假设两条路由给同一个数。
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

// 定义在本文件后面。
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
  // 留下目的网格的坐标，供 OpenMagToGeoRect 建矩形子网格。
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

  // 默认开：geo→mag 与磁→地理整球都改走自有地图（权重从路由反解，见 §6.96/§6.97）。
  // `TIEGCM_OWN_REGRID=0` 退回 ESMF 的 apply，用来做 A/B 对照。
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
    // ESMF 的双线性是按目的**单元**定权的（unfudge 用目的单元四角），接缝那一列我们
    // 按点定位的解析规则复现不了（20 号 §6.96），所以把它的四权重从路由里反解出来。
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
    m2g->dst_nlon = out_nlon;  // ApplyRegridRect 按这条行的宽度取目的点
    const int m2g_bad = ExtractOwnMagToGeo(*routes, m2g.get());
    const double secs = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count() /
                        1e6;
    if (m2g_bad == 0) {
      routes->own_mag2geo = std::move(m2g);
      routes->use_own_mag2geo = true;
    } else {  // 有点推不出支撑集就整条退回 ESMF，不做半对半错的地图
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

// 从 geo→mag 路由里反解每个目的点的四个双线性权重填进 map，返回成功的点数（配
// regrid.h 的 AttachEsmfWeights）。初始化时九次整场 apply（约 0.06 秒），换来运行时
// 每一步都不再调 ESMF。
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

// 磁→地理那两条路由的自有地图：源是曲线网格，没有可用的定位公式，所以支撑集也从矩里
// 推（DeriveEsmfSupport）。`point_of` 把地图的目的点序号映到这条路由的目的场下标——
// 整球那条要跳过 ±90 两个极行，矩形那条是恒等。只要有一个点推不出来就不启用（返回
// 失败点数，调用方据此决定）。
static int ExtractOwnMagToGeo(const EsmfDynamoRoutes& routes, RegridMap* map) {
  const int nlon = routes.out_nlon, nlat = routes.out_nlat;
  std::vector<int> point_of(static_cast<std::size_t>(nlon) * nlat);
  for (int j = 0; j < nlat; ++j) {
    for (int i = 0; i < nlon; ++i) {
      point_of[static_cast<std::size_t>(j) * nlon + i] =
          (j + 1) * nlon + i;  // 目的场的首行是 −90 那个极行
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

// 二维路由（geo2 → mag2）那份的权重反解：与三维那条同一套合成源场，只是场没有层。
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

// 临时切换两条 apply 走不走自有地图，返回切换前的状态。对照工具需要 ESMF 的 apply 当
// 参照，而自有地图现在是默认。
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
  // 经度取 i0..i1、纬度取 padded 数组的下标 j0..j1，两段都连续，直接给指针偏移。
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
  // own 地图的支撑集（0 起）：每目的点读 (i0,j0)/(i1,j0)/(i1,j1)/(i0,j1)，
  // j1=min(j0+1,nlat-1)；pole_row>=0 再读整条源纬圈 pole_row。包络取行方向
  // 的并，±2 行 padding（ESMF 边缘单元/接缝口径），钳到 [1,nmlat] 后转 1 起。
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

// 见头文件注释：自有地图那条走 ApplyRegridRect（只算矩形、只回要的层），
// ESMF 参照路径保持原来的「去周期列 → 整域 apply → 抽层」。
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
