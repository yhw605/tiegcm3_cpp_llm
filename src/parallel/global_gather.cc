#include "global_gather.h"

#include <mpi.h>

#include <algorithm>
#include <cstddef>

#include "local_comm.h"

namespace tiegcm {
namespace {

// 本 rank 在全局目标网格里负责的那一块（含端点）。内点版只交内点；晕区版把周期
// 列与极点行也交出去，每个格子仍只有一个 owner。两端任务可能只拿到周期列，
// 内点版夹完是空的。
struct Box {
  int i0 = 1, i1 = 0, j0 = 1, j1 = 0;
  [[nodiscard]] int Ni() const { return i1 - i0 + 1; }
  [[nodiscard]] int Nj() const { return j1 - j0 + 1; }
};

Box OwnedBox(const Grid& grid, const Domain& domain, const bool halo) {
  Box b;
  b.i0 = halo ? domain.Lon0() : std::max(3, domain.Lon0());
  b.i1 = halo ? domain.Lon1() : std::min(grid.Nlon() + 2, domain.Lon1());
  b.j0 = halo && domain.Lat0() == 1 ? 0 : domain.Lat0();
  b.j1 = halo && domain.Lat1() == grid.Nlat() ? grid.Nlat() + 1 : domain.Lat1();
  return b;
}

// 全局下标：内点用 compact (i-3, j-1)，晕区用整网格 (i-1, j)，都是 k 最快。
[[nodiscard]] std::size_t GlobalAt(const Grid& grid, bool halo, int i, int j,
                                   int k, int nlev) {
  const int di = halo ? (i - 1) : (i - 3);
  const int dj = halo ? j : (j - 1);
  const int width = halo ? grid.Nlonp4() : grid.Nlon();
  return (static_cast<std::size_t>(dj) * width + di) * nlev + (k - 1);
}

std::vector<double> GatherBoxed(
    const Grid& grid, const Domain& domain, int nlev, bool halo,
    const std::function<double(int k, int i, int j)>& at) {
  int size = 1;
  int rank = 0;
  MPI_Comm_size(ModelComm(), &size);
  MPI_Comm_rank(ModelComm(), &rank);

  const Box mine = OwnedBox(grid, domain, halo);
  const int ni = mine.Ni();
  const int nj = mine.Nj();
  const bool have = ni > 0 && nj > 0;
  // 空盒子报成 (1,0)，让对端按 rn<=0 跳过。
  const int corners[4] = {have ? mine.i0 : 1, have ? mine.i1 : 0, mine.j0,
                          mine.j1};

  // 先把各 rank 的范围收齐，再按各自长度 Allgatherv；不用假定分解方式。
  std::vector<int> boxes(static_cast<std::size_t>(size) * 4);
  MPI_Allgather(corners, 4, MPI_INT, boxes.data(), 4, MPI_INT, ModelComm());

  std::vector<int> counts(size, 0);
  std::vector<int> displs(size, 0);
  int total = 0;
  for (int r = 0; r < size; ++r) {
    const int* q = boxes.data() + static_cast<std::size_t>(r) * 4;
    const int rn = q[1] - q[0] + 1;
    const int rj = q[3] - q[2] + 1;
    counts[r] = rn > 0 && rj > 0 ? rn * rj * nlev : 0;
    displs[r] = total;
    total += counts[r];
  }

  // 收发缓冲都只留容量：local 的每一格在下面的循环里写，all 由 MPI_Allgatherv
  // 按 counts 之和整块覆写，out 由最后那个 scatter 循环整块覆写（各任务的矩形块
  // 拼起来正好盖住目标网格）。清零在这条链上是纯开销——np16 下六个场每步要抹掉
  // 60 MB。
  std::vector<double> local;
  local.resize(static_cast<std::size_t>(counts[rank]));
  if (have) {
    // 消息布局取 (j, i, k)、k 最快：源场（State 的 Field 是 k 最快）与本地的
    // local 都是连续段。原来写成 (k, j, i)，打包时每次读跨一层的步长、拆解时每次
    // 写跨 nlev 的步长——np16 六个场每步 28 MB 的 strided 访问就是 [dyn] 里
    // gather 那一格的大头。
    for (int j = mine.j0; j <= mine.j1; ++j) {
      for (int i = mine.i0; i <= mine.i1; ++i) {
        const std::size_t base =
            (static_cast<std::size_t>(j - mine.j0) * ni + (i - mine.i0)) * nlev;
        for (int k = 1; k <= nlev; ++k) {
          local[base + static_cast<std::size_t>(k - 1)] = at(k, i, j);
        }
      }
    }
  }

  std::vector<double> all;
  all.resize(static_cast<std::size_t>(total));
  MPI_Allgatherv(local.data(), counts[rank], MPI_DOUBLE, all.data(),
                 counts.data(), displs.data(), MPI_DOUBLE, ModelComm());

  const int out_n = halo ? grid.Nlonp4() : grid.Nlon();
  const int out_j = halo ? grid.Nlat() + 2 : grid.Nlat();
  std::vector<double> out;
  out.resize(static_cast<std::size_t>(out_n) * out_j * nlev);
  for (int r = 0; r < size; ++r) {
    const int* q = boxes.data() + static_cast<std::size_t>(r) * 4;
    const int rn = q[1] - q[0] + 1;
    const int rj = q[3] - q[2] + 1;
    if (rn <= 0 || rj <= 0) continue;
    for (int j = 0; j < rj; ++j) {
      for (int i = 0; i < rn; ++i) {
        const std::size_t base = static_cast<std::size_t>(displs[r]) +
                                 (static_cast<std::size_t>(j) * rn + i) * nlev;
        for (int k = 1; k <= nlev; ++k) {
          out[GlobalAt(grid, halo, q[0] + i, q[2] + j, k, nlev)] =
              all[base + static_cast<std::size_t>(k - 1)];
        }
      }
    }
  }
  return out;
}

// 只把整份数组交给 root：非 root 交完自己那块就返回，不分配整球数组、也不做那
// 590k 次的逐格散写。发电机收集里六个场的「所有人收全份」是这一格的主要成本，
// 而 np16 下大多数 rank 一个场都用不到（重网格按 rank 分工，见 dynamo_inputs 的
// owns 规则）。所有 rank 都必须参加这个 collective。
void GatherBoxedToRoot(const Grid& grid, const Domain& domain, int nlev,
                       bool halo,
                       const std::function<double(int k, int i, int j)>& at,
                       const int root, std::vector<double>* out) {
  int size = 1;
  int rank = 0;
  MPI_Comm_size(ModelComm(), &size);
  MPI_Comm_rank(ModelComm(), &rank);

  const Box mine = OwnedBox(grid, domain, halo);
  const int ni = mine.Ni();
  const int nj = mine.Nj();
  const bool have = ni > 0 && nj > 0;
  const int corners[4] = {have ? mine.i0 : 1, have ? mine.i1 : 0, mine.j0,
                          mine.j1};

  std::vector<int> boxes(static_cast<std::size_t>(size) * 4);
  MPI_Allgather(corners, 4, MPI_INT, boxes.data(), 4, MPI_INT, ModelComm());

  std::vector<int> counts(static_cast<std::size_t>(size), 0);
  std::vector<int> displs(static_cast<std::size_t>(size), 0);
  int total = 0;
  for (int r = 0; r < size; ++r) {
    const int* q = boxes.data() + static_cast<std::size_t>(r) * 4;
    const int rn = q[1] - q[0] + 1;
    const int rj = q[3] - q[2] + 1;
    counts[r] = rn > 0 && rj > 0 ? rn * rj * nlev : 0;
    displs[r] = total;
    total += counts[r];
  }

  std::vector<double> local;
  local.resize(static_cast<std::size_t>(counts[rank]));
  if (have) {
    for (int j = mine.j0; j <= mine.j1; ++j) {
      for (int i = mine.i0; i <= mine.i1; ++i) {
        for (int k = 1; k <= nlev; ++k) {
          const std::size_t p =
              (static_cast<std::size_t>(j - mine.j0) * ni + (i - mine.i0)) *
                  nlev +
              (k - 1);
          local[p] = at(k, i, j);
        }
      }
    }
  }

  std::vector<double> all;
  const int out_n = halo ? grid.Nlonp4() : grid.Nlon();
  const int out_j = halo ? grid.Nlat() + 2 : grid.Nlat();
  const bool receive = rank == root;
  if (receive) {
    all.resize(static_cast<std::size_t>(total));
    out->resize(static_cast<std::size_t>(out_n) * out_j * nlev);
  }
  MPI_Gatherv(local.data(), counts[rank], MPI_DOUBLE,
              receive ? all.data() : nullptr, receive ? counts.data() : nullptr,
              receive ? displs.data() : nullptr, MPI_DOUBLE, root, ModelComm());
  if (!receive) {
    out->clear();
    return;
  }
  // root 侧的散写仍是逐格，但只有 root 付这笔；布局 (j, i, k) 让收发两边都是
  // k 最快的连续段（与 8d2c89d 同一个理由）。
  for (int r = 0; r < size; ++r) {
    const int* q = boxes.data() + static_cast<std::size_t>(r) * 4;
    const int rn = q[1] - q[0] + 1;
    const int rj = q[3] - q[2] + 1;
    if (rn <= 0 || rj <= 0) {
      continue;
    }
    for (int j = 0; j < rj; ++j) {
      for (int i = 0; i < rn; ++i) {
        const std::size_t from = static_cast<std::size_t>(displs[r]) +
                                 (static_cast<std::size_t>(j) * rn + i) * nlev;
        for (int k = 1; k <= nlev; ++k) {
          (*out)[GlobalAt(grid, halo, q[0] + i, q[2] + j, k, nlev)] =
              all[from + static_cast<std::size_t>(k - 1)];
        }
      }
    }
  }
}

}  // namespace

namespace {

// wants[f].roots 里有没有 q（升序列表，线性找即可）
bool ListsRank(const std::vector<int>& roots, const int q) {
  for (const int r : roots) {
    if (r == q) return true;
  }
  return false;
}

}  // namespace

void GatherGlobalFieldsToRoots(const Grid& grid, const Domain& domain,
                               const int nlev,
                               const std::vector<GlobalFieldWants>& wants,
                               GlobalGatherScratch* sc,
                               std::vector<std::vector<double>>* out) {
  int size = 1;
  int rank = 0;
  MPI_Comm_size(ModelComm(), &size);
  MPI_Comm_rank(ModelComm(), &rank);
  const int nf = static_cast<int>(wants.size());
  // 目的地按步复用容量：`assign(nf, {})` 会把六份缓冲连同容量一起丢掉，于是每一步
  // 都要重新 mmap 一遍（20 号 §6.102）。不需要的场留旧数据没人读——谁读哪场由
  // DynamoGeoNeedsSchedule 决定，与这里的 roots 是同一张表。
  if (out->size() != static_cast<std::size_t>(nf)) {
    out->resize(static_cast<std::size_t>(nf));
  }

  const Box mine = OwnedBox(grid, domain, /*halo=*/false);
  const int ni = mine.Ni();
  const int nj = mine.Nj();
  const bool have = ni > 0 && nj > 0;
  const int corners[4] = {have ? mine.i0 : 1, have ? mine.i1 : 0, mine.j0,
                          mine.j1};
  // 盒子表与由它算出的所有段长/位移在一个 run 里不变（分解、场数、层数都不变），
  // 所以这次 Allgather 只做一次，之后每步直接查表 ⇒ 收集段每步只剩一次 collective
  // （20 号 §6.104）。
  std::vector<int>& boxes = sc->boxes;
  std::vector<int>& blk = sc->blk;
  std::vector<int>& nneed = sc->nneed;
  std::vector<int>& scount = sc->scount;
  std::vector<int>& sdisp = sc->sdisp;
  std::vector<int>& rcount = sc->rcount;
  std::vector<int>& rdisp = sc->rdisp;
  bool tiles_sphere = sc->tiles;
  int ts = sc->ts;
  int tr = sc->tr;
  if (sc->ready != size || sc->ready_nf != nf || sc->ready_nlev != nlev) {
    boxes.resize(static_cast<std::size_t>(size) * 4);
    MPI_Allgather(corners, 4, MPI_INT, boxes.data(), 4, MPI_INT, ModelComm());

    // 每个 rank 的**本地块**大小（发出去的那一段的字节数按块算，各 sender 不同）
    blk.assign(static_cast<std::size_t>(size), 0);
    std::size_t covered =
        0;  // 所有 sender 的盒子一共盖到多少列（判要不要补零）
    for (int r = 0; r < size; ++r) {
      const int* q = boxes.data() + static_cast<std::size_t>(r) * 4;
      const int rn = q[1] - q[0] + 1;
      const int rj = q[3] - q[2] + 1;
      blk[static_cast<std::size_t>(r)] = rn > 0 && rj > 0 ? rn * rj * nlev : 0;
      if (rn > 0 && rj > 0) {
        covered += static_cast<std::size_t>(rn) * rj;
      }
    }
    tiles_sphere =
        covered == static_cast<std::size_t>(grid.Nlon()) * grid.Nlat();

    nneed.assign(static_cast<std::size_t>(size), 0);
    for (int f = 0; f < nf; ++f) {
      for (const int q : wants[static_cast<std::size_t>(f)].roots) {
        ++nneed[static_cast<std::size_t>(q)];
      }
    }

    scount.resize(static_cast<std::size_t>(size));
    sdisp.resize(static_cast<std::size_t>(size));
    rcount.resize(static_cast<std::size_t>(size));
    rdisp.resize(static_cast<std::size_t>(size));
    ts = 0;
    tr = 0;
    for (int q = 0; q < size; ++q) {
      scount[static_cast<std::size_t>(q)] = nneed[static_cast<std::size_t>(q)] *
                                            blk[static_cast<std::size_t>(rank)];
      sdisp[static_cast<std::size_t>(q)] = ts;
      ts += scount[static_cast<std::size_t>(q)];
    }
    for (int p = 0; p < size; ++p) {
      rcount[static_cast<std::size_t>(p)] =
          nneed[static_cast<std::size_t>(rank)] *
          blk[static_cast<std::size_t>(p)];
      rdisp[static_cast<std::size_t>(p)] = tr;
      tr += rcount[static_cast<std::size_t>(p)];
    }
    sc->ready = size;
    sc->ready_nf = nf;
    sc->ready_nlev = nlev;
    sc->tiles = tiles_sphere;
    sc->ts = ts;
    sc->tr = tr;
  }

  // 打包：每场只做一次逐格读（这是唯一动的地方，读的还是同一格同一值），再 memcpy
  // 给需要它的每个 root。段序：收件人名下按场号升序——两边同一条约定。
  std::vector<double>& sbuf = sc->pack;
  sbuf.resize(
      static_cast<std::size_t>(ts));  // 每一段都会被 copy_n 覆盖，不预置零
  std::vector<double>& local = sc->local;
  local.resize(
      static_cast<std::size_t>(have ? blk[static_cast<std::size_t>(rank)] : 0));
  for (int f = 0; f < nf; ++f) {
    const auto& w = wants[static_cast<std::size_t>(f)];
    if (w.roots.empty()) {
      continue;
    }
    if (have) {
      for (int j = 0; j < nj; ++j) {
        for (int i = 0; i < ni; ++i) {
          const std::size_t base =
              (static_cast<std::size_t>(j) * ni + i) * nlev;
          for (int k = 1; k <= nlev; ++k) {
            local[base + static_cast<std::size_t>(k - 1)] =
                w.at(k, mine.i0 + i, mine.j0 + j, w.level);
          }
        }
      }
    }
    for (const int q : w.roots) {
      int slot = 0;
      for (int g = 0; g < f; ++g) {
        if (ListsRank(wants[static_cast<std::size_t>(g)].roots, q)) {
          ++slot;
        }
      }
      if (have && blk[static_cast<std::size_t>(rank)] > 0) {
        std::copy_n(
            local.data(),
            static_cast<std::size_t>(blk[static_cast<std::size_t>(rank)]),
            sbuf.begin() + static_cast<std::ptrdiff_t>(
                               sdisp[static_cast<std::size_t>(q)] +
                               static_cast<std::size_t>(slot) *
                                   blk[static_cast<std::size_t>(rank)]));
      }
    }
  }

  std::vector<double>& rbuf = sc->stage;
  rbuf.resize(static_cast<std::size_t>(tr));  // 收到的段全部由 MPI 写满
  MPI_Alltoallv(sbuf.data(), scount.data(), sdisp.data(), MPI_DOUBLE,
                rbuf.data(), rcount.data(), rdisp.data(), MPI_DOUBLE,
                ModelComm());

  // 拆包：本 rank 需要的每份场，按 sender 的盒子写回整域布局（GlobalAt 与 ToRoot 那份
  // 同一个索引，所以逐位相同）。
  for (int f = 0; f < nf; ++f) {
    if (!ListsRank(wants[static_cast<std::size_t>(f)].roots, rank)) {
      continue;
    }
    int slot = 0;
    for (int g = 0; g < f; ++g) {
      if (ListsRank(wants[static_cast<std::size_t>(g)].roots, rank)) {
        ++slot;
      }
    }
    std::vector<double>& dst = (*out)[static_cast<std::size_t>(f)];
    const std::size_t nfull =
        static_cast<std::size_t>(grid.Nlon()) * grid.Nlat() * nlev;
    if (tiles_sphere) {
      // 各 sender 的盒子正好铺满整域且互不重叠：下面那趟拆包会覆盖每一格。
      dst.resize(nfull);
    } else {
      dst.assign(nfull, 0.0);  // 拼不满（换了分解或有重叠）时留 0，与旧口径一致
    }
    for (int p = 0; p < size; ++p) {
      const int* q = boxes.data() + static_cast<std::size_t>(p) * 4;
      const int rn = q[1] - q[0] + 1;
      const int rj = q[3] - q[2] + 1;
      if (rn <= 0 || rj <= 0) {
        continue;
      }
      const std::size_t base =
          static_cast<std::size_t>(rdisp[static_cast<std::size_t>(p)]) +
          static_cast<std::size_t>(slot) * blk[static_cast<std::size_t>(p)];
      for (int j = 0; j < rj; ++j) {
        for (int i = 0; i < rn; ++i) {
          const std::size_t from =
              base + (static_cast<std::size_t>(j) * rn + i) * nlev;
          for (int k = 1; k <= nlev; ++k) {
            dst[GlobalAt(grid, /*halo=*/false, q[0] + i, q[2] + j, k, nlev)] =
                rbuf[from + static_cast<std::size_t>(k - 1)];
          }
        }
      }
    }
  }
}

std::vector<double> GatherGlobal3d(
    const Grid& grid, const Domain& domain, int nlev,
    const std::function<double(int k, int i, int j)>& at) {
  return GatherBoxed(grid, domain, nlev, /*halo=*/false, at);
}

std::vector<double> GatherGlobal4d(
    const Grid& grid, const Domain& domain, int nlev, int time_level,
    const std::function<double(int k, int i, int j, int level)>& at) {
  return GatherBoxed(
      grid, domain, nlev, /*halo=*/false,
      [&](int k, int i, int j) { return at(k, i, j, time_level); });
}

std::vector<double> GatherGlobalHalo3d(
    const Grid& grid, const Domain& domain, int nlev,
    const std::function<double(int k, int i, int j)>& at) {
  return GatherBoxed(grid, domain, nlev, /*halo=*/true, at);
}

std::vector<double> GatherGlobalHalo4d(
    const Grid& grid, const Domain& domain, int nlev, int time_level,
    const std::function<double(int k, int i, int j, int level)>& at) {
  return GatherBoxed(
      grid, domain, nlev, /*halo=*/true,
      [&](int k, int i, int j) { return at(k, i, j, time_level); });
}

void GatherGlobal3dToRoot(const Grid& grid, const Domain& domain,
                          const int nlev,
                          const std::function<double(int k, int i, int j)>& at,
                          const int root, std::vector<double>* out) {
  GatherBoxedToRoot(grid, domain, nlev, /*halo=*/false, at, root, out);
}

void GatherGlobal4dToRoot(
    const Grid& grid, const Domain& domain, const int nlev,
    const int time_level,
    const std::function<double(int k, int i, int j, int level)>& at,
    const int root, std::vector<double>* out) {
  GatherBoxedToRoot(
      grid, domain, nlev, /*halo=*/false,
      [&](int k, int i, int j) { return at(k, i, j, time_level); }, root, out);
}

}  // namespace tiegcm