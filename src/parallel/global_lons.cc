#include "global_lons.h"

#include <mpi.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <utility>
#include <vector>

#include "local_comm.h"

namespace tiegcm {
namespace {

int RankOf(int rank_lon, int rank_lat, int ntask_lon) {
  return rank_lat * ntask_lon + rank_lon;
}

MPI_Comm RowCommOf(const Domain& domain, int ntask_lon) {
  static MPI_Comm row_comm = MPI_COMM_NULL;
  static int cached_ntask_lon = 0;
  static int cached_rank_lat = -1;
  static int cached_size = 0;
  int size = 1;
  MPI_Comm_size(ModelComm(), &size);
  if (row_comm == MPI_COMM_NULL || cached_ntask_lon != ntask_lon ||
      cached_size != size || cached_rank_lat != domain.RankLat()) {
    if (row_comm != MPI_COMM_NULL) {
      MPI_Comm_free(&row_comm);
    }
    MPI_Comm_split(ModelComm(), domain.RankLat(), domain.RankLon(), &row_comm);
    cached_ntask_lon = ntask_lon;
    cached_rank_lat = domain.RankLat();
    cached_size = size;
  }
  return row_comm;
}

struct RowSharedState {
  MPI_Win win = MPI_WIN_NULL;
  MPI_Comm comm = MPI_COMM_NULL;
  std::size_t cap_doubles = 0;
  int shared_ok = -1;
  int toggle = 0;
  double* base = nullptr;
};

RowSharedState& GetRowShared() {
  static RowSharedState st;
  return st;
}

// When an entire latitude row resides on the same node, allocate a double-buffered shared-memory window to eliminate MPI_Alltoallv in Gather/Scatter.
double* RowSharedBuf(MPI_Comm row_comm, std::size_t slot_doubles,
                     bool advance_slot) {
  RowSharedState& st = GetRowShared();
  if (st.comm != row_comm) {
    if (st.win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(st.win);
      MPI_Win_free(&st.win);
      st.win = MPI_WIN_NULL;
    }
    st.comm = row_comm;
    st.cap_doubles = 0;
    st.base = nullptr;
    st.toggle = 0;
    MPI_Comm sh = MPI_COMM_NULL;
    MPI_Comm_split_type(row_comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &sh);
    int ns = 0, rs = 1;
    MPI_Comm_size(sh, &ns);
    MPI_Comm_size(row_comm, &rs);
    MPI_Comm_free(&sh);
    st.shared_ok = (ns == rs) ? 1 : 0;
  }
  if (st.shared_ok != 1) {
    return nullptr;
  }
  const std::size_t need = slot_doubles * 2;
  if (st.win == MPI_WIN_NULL || need > st.cap_doubles) {
    if (st.win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(st.win);
      MPI_Win_free(&st.win);
      st.win = MPI_WIN_NULL;
    }
    int rrank = 0;
    MPI_Comm_rank(row_comm, &rrank);
    MPI_Aint bytes =
        (rrank == 0) ? static_cast<MPI_Aint>(need * sizeof(double)) : 0;
    double* local = nullptr;
    if (MPI_Win_allocate_shared(bytes, static_cast<int>(sizeof(double)),
                                MPI_INFO_NULL, row_comm, &local,
                                &st.win) != MPI_SUCCESS) {
      st.shared_ok = 0;
      return nullptr;
    }
    MPI_Aint sz = 0;
    int disp = 0;
    void* q = nullptr;
    MPI_Win_shared_query(st.win, 0, &sz, &disp, &q);
    st.base = static_cast<double*>(q);
    MPI_Win_lock_all(0, st.win);
    st.cap_doubles = need;
  }
  if (advance_slot) {
    st.toggle ^= 1;
  }
  return st.base + static_cast<std::size_t>(st.toggle) * (st.cap_doubles / 2);
}

void RowSharedSync(MPI_Comm row_comm) {
  RowSharedState& st = GetRowShared();
  MPI_Win_sync(st.win);
  MPI_Barrier(row_comm);
  MPI_Win_sync(st.win);
}

// Disjoint from tags 51-54 used by diag_halo.cc. Reusing the same tag across
// different latitude rows is unambiguous: point-to-point matching keys on
// (source, dest, tag), and each task sends/receives only one message per row.
constexpr int kGatherTag = 61;
constexpr int kScatterTag = 62;

std::size_t SegmentSize(int lev0, int lev1, int lon0, int lon1, int lat0,
                        int lat1) {
  return static_cast<std::size_t>(lev1 - lev0 + 1) *
         static_cast<std::size_t>(lon1 - lon0 + 1) *
         static_cast<std::size_t>(lat1 - lat0 + 1);
}

// Packing order matches mpi.F sndbuf(k,1:nlons,j-j0+1): level fastest, then longitude, then latitude.
void Pack(const Field<3>& field, int lev0, int lev1, int lon0, int lon1,
          int lat0, int lat1, double* buffer) {
  const std::size_t nlev = static_cast<std::size_t>(lev1 - lev0 + 1);
  const std::size_t col_bytes = nlev * sizeof(double);
  double* dst = buffer;
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      std::memcpy(dst, field.ColumnK(lev0, lev1, i, j).data(), col_bytes);
      dst += nlev;
    }
  }
}

void Unpack(Field<3>* field, int lev0, int lev1, int lon0, int lon1, int lat0,
            int lat1, const double* buffer) {
  const std::size_t nlev = static_cast<std::size_t>(lev1 - lev0 + 1);
  const std::size_t col_bytes = nlev * sizeof(double);
  const double* src = buffer;
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      std::memcpy(field->ColumnK(lev0, lev1, i, j).data(), src, col_bytes);
      src += nlev;
    }
  }
}

}  // namespace

void GatherLons3d(const Grid& grid, const Domain& domain, const int ntask_lon,
                  const int lev0, const int lev1, Field<3>* field) {
  if (ntask_lon == 1) {
    return;
  }
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const int nlonp4 = grid.Nlonp4();
  const int row = domain.RankLat();

  if (domain.RankLon() == 0) {
    // Post all irecvs before waitall. Senders use blocking send while receivers
    // are already posted, avoiding deadlock—order matches mpi.F:2611-2623.
    std::vector<MPI_Request> requests(static_cast<std::size_t>(ntask_lon - 1));
    std::vector<std::vector<double>> buffers(
        static_cast<std::size_t>(ntask_lon - 1));
    for (int t = 1; t < ntask_lon; ++t) {
      const auto [lon0, lon1] = Distribute1d(1, nlonp4, ntask_lon, t);
      buffers[static_cast<std::size_t>(t - 1)].resize(
          SegmentSize(lev0, lev1, lon0, lon1, lat0, lat1));
      MPI_Irecv(
          buffers[static_cast<std::size_t>(t - 1)].data(),
          static_cast<int>(buffers[static_cast<std::size_t>(t - 1)].size()),
          MPI_DOUBLE, RankOf(t, row, ntask_lon), kGatherTag, ModelComm(),
          &requests[static_cast<std::size_t>(t - 1)]);
    }
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                MPI_STATUSES_IGNORE);
    for (int t = 1; t < ntask_lon; ++t) {
      const auto [lon0, lon1] = Distribute1d(1, nlonp4, ntask_lon, t);
      Unpack(field, lev0, lev1, lon0, lon1, lat0, lat1,
             buffers[static_cast<std::size_t>(t - 1)].data());
    }
    return;
  }

  const std::size_t count =
      SegmentSize(lev0, lev1, domain.Lon0(), domain.Lon1(), lat0, lat1);
  std::vector<double> buffer(count);
  Pack(*field, lev0, lev1, domain.Lon0(), domain.Lon1(), lat0, lat1,
       buffer.data());
  MPI_Send(buffer.data(), static_cast<int>(count), MPI_DOUBLE,
           RankOf(0, row, ntask_lon), kGatherTag, ModelComm());
}

void ScatterLons3d(const Grid& grid, const Domain& domain, const int ntask_lon,
                   const int lev0, const int lev1, Field<3>* field) {
  if (ntask_lon == 1) {
    return;
  }
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const int nlonp4 = grid.Nlonp4();
  const int row = domain.RankLat();

  if (domain.RankLon() == 0) {
    std::vector<MPI_Request> requests(static_cast<std::size_t>(ntask_lon - 1));
    std::vector<std::vector<double>> buffers(
        static_cast<std::size_t>(ntask_lon - 1));
    for (int t = 1; t < ntask_lon; ++t) {
      const auto [lon0, lon1] = Distribute1d(1, nlonp4, ntask_lon, t);
      auto& buffer = buffers[static_cast<std::size_t>(t - 1)];
      buffer.resize(SegmentSize(lev0, lev1, lon0, lon1, lat0, lat1));
      Pack(*field, lev0, lev1, lon0, lon1, lat0, lat1, buffer.data());
      MPI_Isend(buffer.data(), static_cast<int>(buffer.size()), MPI_DOUBLE,
                RankOf(t, row, ntask_lon), kScatterTag, ModelComm(),
                &requests[static_cast<std::size_t>(t - 1)]);
    }
    // Buffers live on the stack (local scope), so wait for sends to complete before returning.
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                MPI_STATUSES_IGNORE);
    return;
  }

  const std::size_t count =
      SegmentSize(lev0, lev1, domain.Lon0(), domain.Lon1(), lat0, lat1);
  std::vector<double> buffer(count);
  MPI_Recv(buffer.data(), static_cast<int>(count), MPI_DOUBLE,
           RankOf(0, row, ntask_lon), kScatterTag, ModelComm(),
           MPI_STATUS_IGNORE);
  Unpack(field, lev0, lev1, domain.Lon0(), domain.Lon1(), lat0, lat1,
         buffer.data());
}

namespace {

// Slice of this row's interior latitudes assigned to this rank (partitioning
// matches Distribute1d verbatim). For an empty slice, second < first.
std::pair<int, int> LatChunk(const Domain& domain, const int ntask_lon) {
  const int lat0 = domain.Lat0(), lat1 = domain.Lat1();
  const auto [c0, c1] =
      Distribute1d(1, lat1 - lat0 + 1, ntask_lon, domain.RankLon());
  return {lat0 + c0 - 1, lat0 + c1 - 1};
}

// Single Alltoallv within the same-latitude row communicator row_comm (ntask_lon ranks).
void RowAlltoallv(MPI_Comm row_comm, const int rsize,
                  const std::vector<int>& send_counts,
                  const std::vector<int>& recv_counts,
                  const std::vector<double>& send_buf,
                  std::vector<double>& recv_buf) {
  static thread_local std::vector<int> sdispls, rdispls;
  sdispls.resize(static_cast<std::size_t>(rsize));
  rdispls.resize(static_cast<std::size_t>(rsize));
  int st = 0, rt = 0;
  for (int p = 0; p < rsize; ++p) {
    sdispls[static_cast<std::size_t>(p)] = st;
    rdispls[static_cast<std::size_t>(p)] = rt;
    st += send_counts[static_cast<std::size_t>(p)];
    rt += recv_counts[static_cast<std::size_t>(p)];
  }
  recv_buf.resize(static_cast<std::size_t>(rt));
  MPI_Alltoallv(send_buf.data(), send_counts.data(), sdispls.data(), MPI_DOUBLE,
                recv_buf.data(), recv_counts.data(), rdispls.data(), MPI_DOUBLE,
                row_comm);
}

}  // namespace

void EnsureGlobalLonsRowComm(const Domain& domain, int ntask_lon) {
  if (ntask_lon > 1) {
    (void)RowCommOf(domain, ntask_lon);
  }
}

std::pair<int, int> GatherLonsToLatChunks(const Grid& grid,
                                          const Domain& domain,
                                          const int ntask_lon, const int lev0,
                                          const int lev1, Field<3>* field) {
  const std::pair<int, int> chunk = LatChunk(domain, ntask_lon);
  if (ntask_lon == 1) {
    return chunk;
  }
  const int lat0 = domain.Lat0(), lat1 = domain.Lat1();
  const int nlat = lat1 - lat0 + 1;
  const int nlev = lev1 - lev0 + 1;
  const int nlonp4 = grid.Nlonp4();
  const int my_lon0 = domain.Lon0(), my_lon1 = domain.Lon1();
  const int my_cols = my_lon1 - my_lon0 + 1;
  const int my_rows =
      chunk.second >= chunk.first ? chunk.second - chunk.first + 1 : 0;

  MPI_Comm row_comm = RowCommOf(domain, ntask_lon);
  const std::size_t row_stride =
      static_cast<std::size_t>(nlev) * static_cast<std::size_t>(nlonp4);
  const std::size_t slot_doubles = row_stride * static_cast<std::size_t>(nlat);
  if (double* sh = RowSharedBuf(row_comm, slot_doubles, true); sh != nullptr) {
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    for (int j = lat0; j <= lat1; ++j) {
      double* dst_row = sh + static_cast<std::size_t>(j - lat0) * row_stride;
      for (int i = my_lon0; i <= my_lon1; ++i) {
        std::memcpy(dst_row + static_cast<std::size_t>(i - 1) * nlev,
                    field->ColumnK(lev0, lev1, i, j).data(), col_bytes);
      }
    }
    RowSharedSync(row_comm);
    if (my_rows > 0) {
      std::memcpy(
          field->LongitudeSlice(1, nlonp4, chunk.first).data(),
          sh + static_cast<std::size_t>(chunk.first - lat0) * row_stride,
          static_cast<std::size_t>(my_rows) * row_stride * sizeof(double));
    }
    return chunk;
  }

  static thread_local std::vector<double> send_buf, recv_buf;
  static thread_local std::vector<int> send_counts, recv_counts;
  static thread_local std::vector<std::array<int, 4>> peer;
  send_buf.resize(static_cast<std::size_t>(nlev) *
                  static_cast<std::size_t>(my_cols) *
                  static_cast<std::size_t>(nlat));
  Pack(*field, lev0, lev1, my_lon0, my_lon1, lat0, lat1, send_buf.data());

  send_counts.assign(static_cast<std::size_t>(ntask_lon), 0);
  recv_counts.assign(static_cast<std::size_t>(ntask_lon), 0);
  peer.resize(static_cast<std::size_t>(ntask_lon));
  for (int p_lon = 0; p_lon < ntask_lon; ++p_lon) {
    const auto [c0, c1] = Distribute1d(1, nlat, ntask_lon, p_lon);
    send_counts[static_cast<std::size_t>(p_lon)] =
        nlev * my_cols * (c1 - c0 + 1);
    const auto [l0, l1] = Distribute1d(1, nlonp4, ntask_lon, p_lon);
    recv_counts[static_cast<std::size_t>(p_lon)] =
        nlev * (l1 - l0 + 1) * my_rows;
    peer[static_cast<std::size_t>(p_lon)] = {l0, l1, lat0 + c0 - 1,
                                             lat0 + c1 - 1};
  }
  RowAlltoallv(row_comm, ntask_lon, send_counts, recv_counts, send_buf,
               recv_buf);

  int rt = 0;
  for (int p_lon = 0; p_lon < ntask_lon; ++p_lon) {
    const auto& pc = peer[static_cast<std::size_t>(p_lon)];
    if (pc[1] < pc[0]) {
      continue;
    }
    Unpack(field, lev0, lev1, pc[0], pc[1], chunk.first, chunk.second,
           recv_buf.data() + rt);
    rt += recv_counts[static_cast<std::size_t>(p_lon)];
  }
  return chunk;
}

void ScatterLonsFromLatChunks(const Grid& grid, const Domain& domain,
                              const int ntask_lon, const int lev0,
                              const int lev1, Field<3>* field) {
  if (ntask_lon == 1) {
    return;
  }
  const int lat0 = domain.Lat0(), lat1 = domain.Lat1();
  const int nlat = lat1 - lat0 + 1;
  const int nlev = lev1 - lev0 + 1;
  const int nlonp4 = grid.Nlonp4();
  const auto chunk = LatChunk(domain, ntask_lon);
  const int my_rows =
      chunk.second >= chunk.first ? chunk.second - chunk.first + 1 : 0;
  const int my_lon0 = domain.Lon0(), my_lon1 = domain.Lon1();
  const int my_cols = my_lon1 - my_lon0 + 1;

  MPI_Comm row_comm = RowCommOf(domain, ntask_lon);
  const std::size_t row_stride =
      static_cast<std::size_t>(nlev) * static_cast<std::size_t>(nlonp4);
  const std::size_t slot_doubles = row_stride * static_cast<std::size_t>(nlat);
  if (double* sh = RowSharedBuf(row_comm, slot_doubles, true); sh != nullptr) {
    if (my_rows > 0) {
      std::memcpy(
          sh + static_cast<std::size_t>(chunk.first - lat0) * row_stride,
          field->LongitudeSlice(1, nlonp4, chunk.first).data(),
          static_cast<std::size_t>(my_rows) * row_stride * sizeof(double));
    }
    RowSharedSync(row_comm);
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    for (int j = lat0; j <= lat1; ++j) {
      const double* src_row =
          sh + static_cast<std::size_t>(j - lat0) * row_stride;
      for (int i = my_lon0; i <= my_lon1; ++i) {
        std::memcpy(field->ColumnK(lev0, lev1, i, j).data(),
                    src_row + static_cast<std::size_t>(i - 1) * nlev,
                    col_bytes);
      }
    }
    return;
  }

  static thread_local std::vector<double> send_buf, recv_buf;
  static thread_local std::vector<int> send_counts, recv_counts;
  static thread_local std::vector<std::array<int, 4>> peer;
  send_counts.assign(static_cast<std::size_t>(ntask_lon), 0);
  recv_counts.assign(static_cast<std::size_t>(ntask_lon), 0);
  peer.resize(static_cast<std::size_t>(ntask_lon));
  int send_total = 0;
  for (int p_lon = 0; p_lon < ntask_lon; ++p_lon) {
    const auto [l0, l1] = Distribute1d(1, nlonp4, ntask_lon, p_lon);
    const auto [c0, c1] = Distribute1d(1, nlat, ntask_lon, p_lon);
    send_counts[static_cast<std::size_t>(p_lon)] =
        nlev * (l1 - l0 + 1) * my_rows;
    recv_counts[static_cast<std::size_t>(p_lon)] =
        nlev * my_cols * (c1 - c0 + 1);
    peer[static_cast<std::size_t>(p_lon)] = {l0, l1, lat0 + c0 - 1,
                                             lat0 + c1 - 1};
    send_total += send_counts[static_cast<std::size_t>(p_lon)];
  }
  send_buf.resize(static_cast<std::size_t>(send_total));
  int st = 0;
  if (my_rows > 0) {
    for (int p_lon = 0; p_lon < ntask_lon; ++p_lon) {
      const auto& pc = peer[static_cast<std::size_t>(p_lon)];
      if (pc[1] < pc[0]) {
        continue;
      }
      Pack(*field, lev0, lev1, pc[0], pc[1], chunk.first, chunk.second,
           send_buf.data() + st);
      st += send_counts[static_cast<std::size_t>(p_lon)];
    }
  }

  RowAlltoallv(row_comm, ntask_lon, send_counts, recv_counts, send_buf,
               recv_buf);

  int rt = 0;
  for (int p_lon = 0; p_lon < ntask_lon; ++p_lon) {
    const auto& pc = peer[static_cast<std::size_t>(p_lon)];
    if (pc[1] < pc[0]) {
      continue;
    }
    Unpack(field, lev0, lev1, my_lon0, my_lon1, pc[2], pc[3],
           recv_buf.data() + rt);
    rt += recv_counts[static_cast<std::size_t>(p_lon)];
  }
}

bool FilterActiveLonsShared(
    const Grid& grid, const Domain& domain, const int ntask_lon, const int lev0,
    const int lev1, const std::span<const int> active_lats, Field<3>* field,
    const std::function<void(int lat, double* slice)>& fn) {
  if (ntask_lon <= 1 || active_lats.empty()) {
    return false;
  }
  const int n_act = static_cast<int>(active_lats.size());
  const int nlev = lev1 - lev0 + 1;
  const int nlonp4 = grid.Nlonp4();
  const int my_lon0 = domain.Lon0(), my_lon1 = domain.Lon1();
  MPI_Comm row_comm = RowCommOf(domain, ntask_lon);
  const std::size_t row_stride =
      static_cast<std::size_t>(nlev) * static_cast<std::size_t>(nlonp4);
  const std::size_t slot_doubles = row_stride * static_cast<std::size_t>(n_act);
  double* sh = RowSharedBuf(row_comm, slot_doubles, true);
  if (sh == nullptr) {
    return false;
  }
  const std::size_t col_bytes = static_cast<std::size_t>(nlev) * sizeof(double);
  for (int r = 0; r < n_act; ++r) {
    const int j = active_lats[static_cast<std::size_t>(r)];
    double* dst_row = sh + static_cast<std::size_t>(r) * row_stride;
    for (int i = my_lon0; i <= my_lon1; ++i) {
      std::memcpy(dst_row + static_cast<std::size_t>(i - 1) * nlev,
                  field->ColumnK(lev0, lev1, i, j).data(), col_bytes);
    }
  }
  RowSharedSync(row_comm);
  const auto [c0, c1] = Distribute1d(1, n_act, ntask_lon, domain.RankLon());
  for (int r = c0 - 1; r <= c1 - 1; ++r) {
    fn(active_lats[static_cast<std::size_t>(r)],
       sh + static_cast<std::size_t>(r) * row_stride);
  }
  RowSharedSync(row_comm);
  for (int r = 0; r < n_act; ++r) {
    const int j = active_lats[static_cast<std::size_t>(r)];
    const double* src_row = sh + static_cast<std::size_t>(r) * row_stride;
    for (int i = my_lon0; i <= my_lon1; ++i) {
      std::memcpy(field->ColumnK(lev0, lev1, i, j).data(),
                  src_row + static_cast<std::size_t>(i - 1) * nlev, col_bytes);
    }
  }
  return true;
}

}  // namespace tiegcm
