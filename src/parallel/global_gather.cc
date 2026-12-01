#include "global_gather.h"

#include <mpi.h>

#include <algorithm>
#include <cstddef>

#include "local_comm.h"

namespace tiegcm {
namespace {

// Subregion of the global target grid owned by this rank (inclusive). The
// interior variant returns only interior points; the halo variant also includes
// periodic columns and pole rows, while still assigning each cell a single
// owner. Edge tasks that only cover periodic columns yield an empty box after
// clamping in the interior variant.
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

// Global index: compact (i-3, j-1) for interior, full-grid (i-1, j) for halo; k fastest in both.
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
  // Report an empty box as (1,0) so peers skip it via rn<=0.
  const int corners[4] = {have ? mine.i0 : 1, have ? mine.i1 : 0, mine.j0,
                          mine.j1};

  // Gather every rank's box first, then Allgatherv by each rank's length; avoids assuming a decomposition.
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

  // Reserve capacity only for send/recv buffers: every element of `local` is
  // written in the loop below, `all` is overwritten across sum(counts) by
  // MPI_Allgatherv, and `out` is overwritten by the final scatter loop (each
  // task's rectangle tiles the target grid). Zero-filling here is pure overhead—
  // at np16 across six fields, it wipes 60 MB every step.
  std::vector<double> local;
  local.resize(static_cast<std::size_t>(counts[rank]));
  if (have) {
    // Message layout is (j, i, k) with k fastest: both the source field (State
    // Field is k-fastest) and `local` are contiguous slices. Using (k, j, i)
    // previously caused strided reads across levels when packing and strided
    // writes across nlev when unpacking—28 MB/step of strided access across six
    // fields at np16 was the bulk of the [dyn] gather time.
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

// Deliver the full array only to `root`: non-root ranks return after sending
// their chunk, avoiding allocating the full-sphere array and ~590k per-cell
// scatters. In the dynamo gather, "everyone receives the full copy" for six
// fields was the dominant cost, whereas at np16 most ranks do not use a single
// field (regridding is partitioned by rank per dynamo_inputs' owns rule). All
// ranks must participate in this collective.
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
  // Root-side scatter is still per-cell, but only root pays it; (j, i, k)
  // layout keeps both send and receive sides contiguous with k fastest (same
  // rationale as 8d2c89d).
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

// Whether wants[f].roots contains q (ascending list, linear scan suffices)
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
  // Reuse destination capacity across steps: `assign(nf, {})` would drop both
  // the six buffers and their capacity, forcing re-mmap on every step (§6.102).
  // Unused fields retain stale data that nobody reads—which rank reads which
  // field is determined by DynamoGeoNeedsSchedule, the same table as `roots` here.
  if (out->size() != static_cast<std::size_t>(nf)) {
    out->resize(static_cast<std::size_t>(nf));
  }

  const Box mine = OwnedBox(grid, domain, /*halo=*/false);
  const int ni = mine.Ni();
  const int nj = mine.Nj();
  const bool have = ni > 0 && nj > 0;
  const int corners[4] = {have ? mine.i0 : 1, have ? mine.i1 : 0, mine.j0,
                          mine.j1};
  // The box table and all derived segment lengths/displacements are invariant
  // within a run (decomposition, field count, and levels never change), so this
  // Allgather runs once and subsequent steps look up the cached schedule =>
  // gather takes only one collective per step (§6.104).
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

    // Each rank's **local block** size (sent segment byte count depends on block, varies by sender)
    blk.assign(static_cast<std::size_t>(size), 0);
    std::size_t covered =
        0;  // Total columns covered by all senders' boxes (determines if zero-padding is needed)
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

  // Pack: read each cell once per field (the only touch point, reading the same
  // value from the same cell), then memcpy to each root that needs it. Segment
  // order: ascending field index under each recipient—same convention on both sides.
  std::vector<double>& sbuf = sc->pack;
  sbuf.resize(
      static_cast<std::size_t>(ts));  // Every segment is overwritten by copy_n; skip zero-init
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
  rbuf.resize(static_cast<std::size_t>(tr));  // All received segments are completely filled by MPI
  MPI_Alltoallv(sbuf.data(), scount.data(), sdisp.data(), MPI_DOUBLE,
                rbuf.data(), rcount.data(), rdisp.data(), MPI_DOUBLE,
                ModelComm());

  // Unpack: write each field needed by this rank into full-domain layout per
  // sender box (uses the same GlobalAt index as the ToRoot path, so bit-exact).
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
      // Sender boxes tile the full domain without overlap: the unpack loop below overwrites every cell.
      dst.resize(nfull);
    } else {
      dst.assign(nfull, 0.0);  // Leave 0 if incomplete coverage (changed decomposition or overlap), matching legacy behavior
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