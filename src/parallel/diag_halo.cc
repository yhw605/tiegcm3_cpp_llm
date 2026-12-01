#include "diag_halo.h"

#include <mpi.h>

#include <cstddef>
#include <cstring>
#include <vector>

#include "local_comm.h"

namespace tiegcm {
namespace {

int RankOf(int rank_lon, int rank_lat, int ntask_lon) {
  return rank_lat * ntask_lon + rank_lon;
}

// 与 halo.cc 的 RowComm 同一件事：极点交换的行通信域只由分解决定，一个算例里
// 不变。ExchangePoleHalos3d 每步要走二十多次（oplus 十个子步各两次，再加 prep
// 与 n2），每次 split+free 都是全体 rank 的集合调用。
MPI_Comm RowComm(const Domain& domain, int ntask_lon, int ntask_lat) {
  static MPI_Comm row = MPI_COMM_NULL;
  static int cached_lon = 0;
  static int cached_lat = 0;
  if (row == MPI_COMM_NULL || cached_lon != ntask_lon ||
      cached_lat != ntask_lat) {
    if (row != MPI_COMM_NULL) {
      MPI_Comm_free(&row);
    }
    MPI_Comm_split(ModelComm(), domain.RankLat(), domain.RankLon(), &row);
    cached_lon = ntask_lon;
    cached_lat = ntask_lat;
  }
  return row;
}

struct PoleRowSharedState {
  MPI_Win win = MPI_WIN_NULL;
  MPI_Comm comm = MPI_COMM_NULL;
  std::size_t cap_doubles = 0;
  int shared_ok = -1;
  int toggle = 0;
  double* base = nullptr;
};

double* PoleRowSharedBuf(MPI_Comm row_comm, std::size_t slot_doubles,
                         MPI_Win* out_win) {
  static PoleRowSharedState st;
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
  st.toggle ^= 1;
  *out_win = st.win;
  return st.base + static_cast<std::size_t>(st.toggle) * slot_doubles;
}

struct DiagHaloSharedState {
  MPI_Win win = MPI_WIN_NULL;
  std::size_t per_dir_cap = 0;
  int cached_size = -1;
  int shared_ok = -1;
  int toggle = 0;
  double* base = nullptr;
};

// 每个 rank 拥有 2(方向) × 2(双缓冲槽) × per_dir_cap 的共享内存接收区。
// 邻接发送方直接把数据 pack 进接收方的对应槽位，再以 0 字节 MPI_Isend/Irecv/Waitall
// 通知对方，省掉 MPI 数据载荷拷贝与本端 send_buf。
double* DiagHaloSharedBase(std::size_t per_dir, int size, int rank,
                           int* out_slot, std::size_t* out_per_dir,
                           MPI_Win* out_win) {
  static DiagHaloSharedState st;
  if (st.shared_ok < 0 || st.cached_size != size) {
    if (st.win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(st.win);
      MPI_Win_free(&st.win);
      st.win = MPI_WIN_NULL;
    }
    st.per_dir_cap = 0;
    st.base = nullptr;
    st.toggle = 0;
    st.cached_size = size;
    MPI_Comm sh = MPI_COMM_NULL;
    MPI_Comm_split_type(ModelComm(), MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &sh);
    int ns = 0;
    MPI_Comm_size(sh, &ns);
    MPI_Comm_free(&sh);
    st.shared_ok = (ns == size) ? 1 : 0;
  }
  if (st.shared_ok != 1) {
    return nullptr;
  }
  if (st.win == MPI_WIN_NULL || per_dir > st.per_dir_cap) {
    if (st.win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(st.win);
      MPI_Win_free(&st.win);
      st.win = MPI_WIN_NULL;
    }
    const std::size_t per_rank = per_dir * 8;
    const std::size_t total = static_cast<std::size_t>(size) * per_rank;
    MPI_Aint bytes =
        (rank == 0) ? static_cast<MPI_Aint>(total * sizeof(double)) : 0;
    double* local = nullptr;
    if (MPI_Win_allocate_shared(bytes, static_cast<int>(sizeof(double)),
                                MPI_INFO_NULL, ModelComm(), &local,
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
    st.per_dir_cap = per_dir;
  }
  st.toggle = (st.toggle + 1) & 3;
  *out_slot = st.toggle;
  *out_per_dir = st.per_dir_cap;
  *out_win = st.win;
  return st.base;
}

// mp_bndlats_f3d：每个任务把自己 lat0,lat0+1 交给南邻、lat1-1,lat1 交给北邻，
// 收回自己的 lat0-2,lat0-1 与 lat1+1,lat1+2。只在内部经度上收发。
void ExchangeLats(const Grid& grid, const Domain& domain, int ntask_lon,
                  int ntask_lat, std::initializer_list<Field<3>*> fields) {
  if (ntask_lat == 1) {
    return;
  }
  const int south =
      domain.RankLat() == 0
          ? MPI_PROC_NULL
          : RankOf(domain.RankLon(), domain.RankLat() - 1, ntask_lon);
  const int north =
      domain.RankLat() + 1 == ntask_lat
          ? MPI_PROC_NULL
          : RankOf(domain.RankLon(), domain.RankLat() + 1, ntask_lon);

  const int nlev = grid.Nlevp1();
  const int i0 = domain.Lon0();
  const int i1 = domain.Lon1();
  const int count = nlev * (i1 - i0 + 1) * 2 * static_cast<int>(fields.size());

  const std::size_t max_lon =
      static_cast<std::size_t>((grid.Nlonp4() + ntask_lon - 1) / ntask_lon + 1);
  const std::size_t max_lat =
      static_cast<std::size_t>((grid.Nlat() + ntask_lat - 1) / ntask_lat + 5);
  const std::size_t per_dir_need = static_cast<std::size_t>(nlev) *
                                   std::max(max_lon, max_lat) * 2 *
                                   fields.size();
  int size = 1, rank = 0;
  LocalComm(&size, &rank);
  int slot_idx = 0;
  std::size_t per_dir = 0;
  MPI_Win win = MPI_WIN_NULL;
  if (double* sh = DiagHaloSharedBase(per_dir_need, size, rank, &slot_idx,
                                      &per_dir, &win);
      sh != nullptr) {
    const std::size_t per_rank = per_dir * 8;
    // dir 0 = from_south (写入 north 邻的 dir 0), dir 1 = from_north (写入 south 邻的 dir 1)
    auto slot_ptr = [&](int r, int dir) -> double* {
      return sh + static_cast<std::size_t>(r) * per_rank +
             static_cast<std::size_t>(slot_idx * 2 + dir) * per_dir;
    };
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    auto pack_into = [&](double* dst, int j_first) {
      for (Field<3>* field : fields) {
        for (int s = 0; s < 2; ++s) {
          for (int i = i0; i <= i1; ++i) {
            std::memcpy(dst, field->ColumnK(1, nlev, i, j_first + s).data(),
                        col_bytes);
            dst += nlev;
          }
        }
      }
    };
    auto unpack_from = [&](const double* src, int j_first) {
      for (Field<3>* field : fields) {
        for (int s = 0; s < 2; ++s) {
          for (int i = i0; i <= i1; ++i) {
            std::memcpy(field->ColumnK(1, nlev, i, j_first + s).data(), src,
                        col_bytes);
            src += nlev;
          }
        }
      }
    };
    if (south != MPI_PROC_NULL) {
      pack_into(slot_ptr(south, 1), domain.Lat0());
    }
    if (north != MPI_PROC_NULL) {
      pack_into(slot_ptr(north, 0), domain.Lat1() - 1);
    }
    MPI_Win_sync(win);
    char sig = 0;
    MPI_Request lat_reqs[4];
    MPI_Isend(&sig, 0, MPI_BYTE, south, 51, ModelComm(), &lat_reqs[0]);
    MPI_Irecv(&sig, 0, MPI_BYTE, north, 51, ModelComm(), &lat_reqs[1]);
    MPI_Isend(&sig, 0, MPI_BYTE, north, 52, ModelComm(), &lat_reqs[2]);
    MPI_Irecv(&sig, 0, MPI_BYTE, south, 52, ModelComm(), &lat_reqs[3]);
    MPI_Waitall(4, lat_reqs, MPI_STATUSES_IGNORE);
    MPI_Win_sync(win);
    if (domain.Lat0() != 1) {
      unpack_from(slot_ptr(rank, 0), domain.Lat0() - 2);
    }
    if (domain.Lat1() != grid.Nlat()) {
      unpack_from(slot_ptr(rank, 1), domain.Lat1() + 1);
    }
    return;
  }

  static thread_local std::vector<double> send_south, send_north, recv_south,
      recv_north;
  send_south.resize(static_cast<std::size_t>(count));
  send_north.resize(static_cast<std::size_t>(count));
  recv_south.resize(static_cast<std::size_t>(count));
  recv_north.resize(static_cast<std::size_t>(count));

  auto pack = [&](std::vector<double>* buffer, int j_first) {
    double* dst = buffer->data();
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    for (Field<3>* field : fields) {
      for (int slot = 0; slot < 2; ++slot) {
        for (int i = i0; i <= i1; ++i) {
          std::memcpy(dst, field->ColumnK(1, nlev, i, j_first + slot).data(),
                      col_bytes);
          dst += nlev;
        }
      }
    }
  };
  auto unpack = [&](const std::vector<double>& buffer, int j_first) {
    const double* src = buffer.data();
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    for (Field<3>* field : fields) {
      for (int slot = 0; slot < 2; ++slot) {
        for (int i = i0; i <= i1; ++i) {
          std::memcpy(field->ColumnK(1, nlev, i, j_first + slot).data(), src,
                      col_bytes);
          src += nlev;
        }
      }
    }
  };

  pack(&send_south, domain.Lat0());
  pack(&send_north, domain.Lat1() - 1);
  // 两次串行 Sendrecv 并成一次 Waitall：四个方向同时在途，省一次握手延迟。
  // 字节、标签、收发配对与原来逐字相同 ⇒ 逐位一致；unpack 仍在 Wait 之后。
  MPI_Request lat_reqs[4];
  MPI_Isend(send_south.data(), count, MPI_DOUBLE, south, 51, ModelComm(),
            &lat_reqs[0]);
  MPI_Irecv(recv_north.data(), count, MPI_DOUBLE, north, 51, ModelComm(),
            &lat_reqs[1]);
  MPI_Isend(send_north.data(), count, MPI_DOUBLE, north, 52, ModelComm(),
            &lat_reqs[2]);
  MPI_Irecv(recv_south.data(), count, MPI_DOUBLE, south, 52, ModelComm(),
            &lat_reqs[3]);
  MPI_Waitall(4, lat_reqs, MPI_STATUSES_IGNORE);

  if (domain.Lat0() != 1) {
    unpack(recv_south, domain.Lat0() - 2);
  }
  if (domain.Lat1() != grid.Nlat()) {
    unpack(recv_north, domain.Lat1() + 1);
  }
}

// mp_bndlons_f3d：同样的形状，但转置到经度方向，且在 lat0-2:lat1+2 整段上收发。
// 全局东西端的 lat 晕区列由经度周期点负责，这里 i0==1 与 i1==nlonp4 的一侧
// 不写，对应 Fortran 里与 dummy（MPI_PROC_NULL）任务通信的说法。
void ExchangeLons(const Grid& grid, const Domain& domain, int ntask_lon,
                  int ntask_lat, std::initializer_list<Field<3>*> fields) {
  if (ntask_lon == 1) {
    return;
  }
  const int west = domain.RankLon() == 0 ? MPI_PROC_NULL
                                         : RankOf(domain.RankLon() - 1,
                                                  domain.RankLat(), ntask_lon);
  const int east =
      domain.RankLon() + 1 == ntask_lon
          ? MPI_PROC_NULL
          : RankOf(domain.RankLon() + 1, domain.RankLat(), ntask_lon);

  const int nlev = grid.Nlevp1();
  const int j0 = domain.Lat0() - 2;
  const int j1 = domain.Lat1() + 2;
  const int count = nlev * (j1 - j0 + 1) * 2 * static_cast<int>(fields.size());

  const std::size_t max_lon =
      static_cast<std::size_t>((grid.Nlonp4() + ntask_lon - 1) / ntask_lon + 1);
  const std::size_t max_lat =
      static_cast<std::size_t>((grid.Nlat() + ntask_lat - 1) / ntask_lat + 5);
  const std::size_t per_dir_need = static_cast<std::size_t>(nlev) *
                                   std::max(max_lon, max_lat) * 2 *
                                   fields.size();
  int size = 1, rank = 0;
  LocalComm(&size, &rank);
  int slot_idx = 0;
  std::size_t per_dir = 0;
  MPI_Win win = MPI_WIN_NULL;
  if (double* sh = DiagHaloSharedBase(per_dir_need, size, rank, &slot_idx,
                                      &per_dir, &win);
      sh != nullptr) {
    const std::size_t per_rank = per_dir * 8;
    auto slot_ptr = [&](int r, int dir) -> double* {
      return sh + static_cast<std::size_t>(r) * per_rank +
             static_cast<std::size_t>(slot_idx * 2 + dir) * per_dir;
    };
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    auto pack_into = [&](double* dst, int i_first) {
      for (Field<3>* field : fields) {
        for (int s = 0; s < 2; ++s) {
          for (int j = j0; j <= j1; ++j) {
            std::memcpy(dst, field->ColumnK(1, nlev, i_first + s, j).data(),
                        col_bytes);
            dst += nlev;
          }
        }
      }
    };
    auto unpack_from = [&](const double* src, int i_first) {
      for (Field<3>* field : fields) {
        for (int s = 0; s < 2; ++s) {
          for (int j = j0; j <= j1; ++j) {
            std::memcpy(field->ColumnK(1, nlev, i_first + s, j).data(), src,
                        col_bytes);
            src += nlev;
          }
        }
      }
    };
    if (west != MPI_PROC_NULL) {
      pack_into(slot_ptr(west, 1), domain.Lon0());
    }
    if (east != MPI_PROC_NULL) {
      pack_into(slot_ptr(east, 0), domain.Lon1() - 1);
    }
    MPI_Win_sync(win);
    char sig = 0;
    MPI_Request lon_reqs[4];
    MPI_Isend(&sig, 0, MPI_BYTE, west, 53, ModelComm(), &lon_reqs[0]);
    MPI_Irecv(&sig, 0, MPI_BYTE, east, 53, ModelComm(), &lon_reqs[1]);
    MPI_Isend(&sig, 0, MPI_BYTE, east, 54, ModelComm(), &lon_reqs[2]);
    MPI_Irecv(&sig, 0, MPI_BYTE, west, 54, ModelComm(), &lon_reqs[3]);
    MPI_Waitall(4, lon_reqs, MPI_STATUSES_IGNORE);
    MPI_Win_sync(win);
    if (domain.Lon0() != 1) {
      unpack_from(slot_ptr(rank, 0), domain.Lon0() - 2);
    }
    if (domain.Lon1() != grid.Nlonp4()) {
      unpack_from(slot_ptr(rank, 1), domain.Lon1() + 1);
    }
    return;
  }

  static thread_local std::vector<double> send_west, send_east, recv_west,
      recv_east;
  send_west.resize(static_cast<std::size_t>(count));
  send_east.resize(static_cast<std::size_t>(count));
  recv_west.resize(static_cast<std::size_t>(count));
  recv_east.resize(static_cast<std::size_t>(count));

  auto pack = [&](std::vector<double>* buffer, int i_first) {
    double* dst = buffer->data();
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    for (Field<3>* field : fields) {
      for (int slot = 0; slot < 2; ++slot) {
        for (int j = j0; j <= j1; ++j) {
          std::memcpy(dst, field->ColumnK(1, nlev, i_first + slot, j).data(),
                      col_bytes);
          dst += nlev;
        }
      }
    }
  };
  auto unpack = [&](const std::vector<double>& buffer, int i_first) {
    const double* src = buffer.data();
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    for (Field<3>* field : fields) {
      for (int slot = 0; slot < 2; ++slot) {
        for (int j = j0; j <= j1; ++j) {
          std::memcpy(field->ColumnK(1, nlev, i_first + slot, j).data(), src,
                      col_bytes);
          src += nlev;
        }
      }
    }
  };

  pack(&send_west, domain.Lon0());
  pack(&send_east, domain.Lon1() - 1);
  // 同上：两次串行 Sendrecv 并成一次 Waitall，省一次握手延迟，逐位一致。
  MPI_Request lon_reqs[4];
  MPI_Isend(send_west.data(), count, MPI_DOUBLE, west, 53, ModelComm(),
            &lon_reqs[0]);
  MPI_Irecv(recv_east.data(), count, MPI_DOUBLE, east, 53, ModelComm(),
            &lon_reqs[1]);
  MPI_Isend(send_east.data(), count, MPI_DOUBLE, east, 54, ModelComm(),
            &lon_reqs[2]);
  MPI_Irecv(recv_west.data(), count, MPI_DOUBLE, west, 54, ModelComm(),
            &lon_reqs[3]);
  MPI_Waitall(4, lon_reqs, MPI_STATUSES_IGNORE);

  if (domain.Lon0() != 1) {
    unpack(recv_west, domain.Lon0() - 2);
  }
  if (domain.Lon1() != grid.Nlonp4()) {
    unpack(recv_east, domain.Lon1() + 1);
  }
}

// mp_polelats_f3d 的跨极搬运：把内部两行（南带 1,2；北带 nlat-1,nlat）在整个
// 经度行上收集，再按对面经度写进自己的最外两圈。填法与 halo.cc 的 FillOnePole
// 一致，只是没有时间维、三维诊断的 polesign 恒为 +1。
void FillPoleRows(const Grid& grid, const Domain& domain, MPI_Comm row,
                  int ntask_lon, int source_j0, int dest_first, int dest_second,
                  std::initializer_list<Field<3>*> fields) {
  const int nlev = grid.Nlevp1();
  const int nowned = domain.Lon1() - domain.Lon0() + 1;
  const int nfields = static_cast<int>(fields.size());
  const int local_count = nfields * nowned * 2 * nlev;
  static thread_local std::vector<int> counts, displ;
  counts.resize(static_cast<std::size_t>(ntask_lon));
  displ.resize(static_cast<std::size_t>(ntask_lon));
  int total = 0;
  for (int rank = 0; rank < ntask_lon; ++rank) {
    const auto [l0, l1] = Distribute1d(1, grid.Nlonp4(), ntask_lon, rank);
    const int c = nfields * (l1 - l0 + 1) * 2 * nlev;
    counts[static_cast<std::size_t>(rank)] = c;
    displ[static_cast<std::size_t>(rank)] = total;
    total += c;
  }

  const std::size_t col_bytes = static_cast<std::size_t>(nlev) * sizeof(double);
  MPI_Win win = MPI_WIN_NULL;
  if (double* sh = PoleRowSharedBuf(row, static_cast<std::size_t>(total), &win);
      sh != nullptr) {
    double* dst = sh + displ[static_cast<std::size_t>(domain.RankLon())];
    for (Field<3>* field : fields) {
      for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
        for (int slot = 0; slot < 2; ++slot) {
          std::memcpy(dst, field->ColumnK(1, nlev, i, source_j0 + slot).data(),
                      col_bytes);
          dst += nlev;
        }
      }
    }
    MPI_Win_sync(win);
    MPI_Barrier(row);
    MPI_Win_sync(win);
    int field_index = 0;
    for (Field<3>* field : fields) {
      for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
        const PolarSource src = PolarSourceOf(i, grid.Nlonp4(), ntask_lon);
        const int i_local = src.lon - src.origin;
        const double* base = sh +
                             displ[static_cast<std::size_t>(src.rank_lon)] +
                             ((field_index * src.count + i_local) * 2) * nlev;
        std::memcpy(field->ColumnK(1, nlev, i, dest_first).data(), base,
                    col_bytes);
        std::memcpy(field->ColumnK(1, nlev, i, dest_second).data(), base + nlev,
                    col_bytes);
      }
      ++field_index;
    }
    return;
  }

  static thread_local std::vector<double> local, gathered;
  local.resize(static_cast<std::size_t>(local_count));
  double* dst = local.data();
  for (Field<3>* field : fields) {
    for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
      for (int slot = 0; slot < 2; ++slot) {
        std::memcpy(dst, field->ColumnK(1, nlev, i, source_j0 + slot).data(),
                    col_bytes);
        dst += nlev;
      }
    }
  }
  gathered.resize(static_cast<std::size_t>(total));
  MPI_Allgatherv(local.data(), local_count, MPI_DOUBLE, gathered.data(),
                 counts.data(), displ.data(), MPI_DOUBLE, row);

  int field_index = 0;
  for (Field<3>* field : fields) {
    for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
      const PolarSource src = PolarSourceOf(i, grid.Nlonp4(), ntask_lon);
      const int i_local = src.lon - src.origin;
      const double* base = gathered.data() +
                           displ[static_cast<std::size_t>(src.rank_lon)] +
                           ((field_index * src.count + i_local) * 2) * nlev;
      std::memcpy(field->ColumnK(1, nlev, i, dest_first).data(), base,
                  col_bytes);
      std::memcpy(field->ColumnK(1, nlev, i, dest_second).data(), base + nlev,
                  col_bytes);
    }
    ++field_index;
  }
}

// mp_periodic_f3d/f2d 的共同骨架。at(s, i, j) 返回一个可写单元，s 是
// 0..cells_per_row-1 的「层」（二维时只有一个），i 是模型经度，j 是纬度。
//
// np=1 走 mpi.F:2940-2947 那一段就地抄：f(1:2) <- f(nlon+1:nlon+2)、
// f(nlonp4-1:nlonp4) <- f(3:4)。np>1 时只有最东与最西两个任务动手
//（mpi.F:2954），西端发自己的 3、4 两列、收对面的 nlonp4-3、nlonp4-2，东端
// 相反。收发各一列两行，所以 count 与 halo.cc 的 PeriodicLongitude 同形。
template <typename At>
void PeriodicSwap(const Grid& grid, const Domain& domain, int ntask_lon,
                  int cells_per_row, int lat0, int lat1, At at) {
  const int nlon = grid.Nlon();
  const int nlonp4 = grid.Nlonp4();
  if (ntask_lon == 1) {
    for (int j = lat0; j <= lat1; ++j) {
      for (int s = 0; s < cells_per_row; ++s) {
        const double v1 = at(s, nlon + 1, j);
        const double v2 = at(s, nlon + 2, j);
        const double v3 = at(s, 3, j);
        const double v4 = at(s, 4, j);
        at(s, 1, j) = v1;
        at(s, 2, j) = v2;
        at(s, nlonp4 - 1, j) = v3;
        at(s, nlonp4, j) = v4;
      }
    }
    return;
  }
  if (domain.RankLon() != 0 && domain.RankLon() + 1 != ntask_lon) {
    return;
  }
  const bool west = domain.RankLon() == 0;
  const int peer =
      RankOf(west ? ntask_lon - 1 : 0, domain.RankLat(), ntask_lon);
  const int send_first = west ? domain.Lon0() + 2 : domain.Lon1() - 3;
  const int recv_first = west ? domain.Lon0() : domain.Lon1() - 1;
  const int count = cells_per_row * (lat1 - lat0 + 1) * 2;
  static thread_local std::vector<double> send_buf, recv_buf;
  send_buf.resize(static_cast<std::size_t>(count));
  recv_buf.resize(static_cast<std::size_t>(count));
  int cursor = 0;
  for (int slot = 0; slot < 2; ++slot) {
    for (int j = lat0; j <= lat1; ++j) {
      for (int s = 0; s < cells_per_row; ++s) {
        send_buf[static_cast<std::size_t>(cursor++)] =
            at(s, send_first + slot, j);
      }
    }
  }
  MPI_Sendrecv(send_buf.data(), count, MPI_DOUBLE, peer, 55, recv_buf.data(),
               count, MPI_DOUBLE, peer, 55, ModelComm(), MPI_STATUS_IGNORE);
  cursor = 0;
  for (int slot = 0; slot < 2; ++slot) {
    for (int j = lat0; j <= lat1; ++j) {
      for (int s = 0; s < cells_per_row; ++s) {
        at(s, recv_first + slot, j) =
            recv_buf[static_cast<std::size_t>(cursor++)];
      }
    }
  }
}

}  // namespace

void ExchangeHalo3d(const Grid& grid, const Domain& domain, int ntask_lon,
                    int ntask_lat, std::initializer_list<Field<3>*> fields) {
  ExchangeLats(grid, domain, ntask_lon, ntask_lat, fields);
  ExchangeLons(grid, domain, ntask_lon, ntask_lat, fields);
}

void ExchangePoleHalos3d(const Grid& grid, const Domain& domain, int ntask_lon,
                         int ntask_lat,
                         std::initializer_list<Field<3>*> fields) {
  // 行通信域是全体 rank 上的集合对象，不在极带的 rank 也要拿到同一份缓存
  //（mpi.F:2321 的早退只跳过填数，不能跳过这次 split）。缓存之后这里不再 free。
  const bool south_edge = domain.RankLat() == 0;
  const bool north_edge = domain.RankLat() + 1 == ntask_lat;
  const MPI_Comm row = RowComm(domain, ntask_lon, ntask_lat);
  if (south_edge) {
    FillPoleRows(grid, domain, row, ntask_lon, 1, 0, -1, fields);
  }
  if (north_edge) {
    FillPoleRows(grid, domain, row, ntask_lon, grid.Nlat() - 1, grid.Nlat() + 2,
                 grid.Nlat() + 1, fields);
  }
}

void ExchangeCrossHaloWidth1_3d(const Grid& grid, const Domain& domain,
                                int ntask_lon, int ntask_lat, Field<3>* field) {
  int size = 1, rank = 0;
  LocalComm(&size, &rank);
  const int nlev = grid.Nlevp1();
  const int i0 = domain.Lon0();
  const int i1 = domain.Lon1();
  const int j0 = domain.Lat0();
  const int j1 = domain.Lat1();
  const int nlonp4 = grid.Nlonp4();
  const int nlat = grid.Nlat();
  const std::size_t col_bytes = static_cast<std::size_t>(nlev) * sizeof(double);

  if (size <= 1) {
    // 串行时只填南北极各 1 行（j=0 <- j=1, j=nlat+1 <- j=nlat）。
    for (int i = i0; i <= i1; ++i) {
      const PolarSource src = PolarSourceOf(i, nlonp4, 1);
      std::memcpy(field->ColumnK(1, nlev, i, 0).data(),
                  field->ColumnK(1, nlev, src.lon, 1).data(), col_bytes);
      std::memcpy(field->ColumnK(1, nlev, i, nlat + 1).data(),
                  field->ColumnK(1, nlev, src.lon, nlat).data(), col_bytes);
    }
    return;
  }

  // 共享窗口：每 rank 5 段 × 4 槽（dir 0=from_south, 1=from_north, 2=from_west,
  // 3=from_east, 4=pole_row），每段容量 max(max_lon, max_lat) * nlev。
  struct CrossSharedState {
    MPI_Win win = MPI_WIN_NULL;
    std::size_t seg_cap = 0;
    int cached_size = -1;
    int shared_ok = -1;
    int toggle = 0;
    double* base = nullptr;
  };
  static CrossSharedState cst;
  if (cst.shared_ok < 0 || cst.cached_size != size) {
    if (cst.win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(cst.win);
      MPI_Win_free(&cst.win);
      cst.win = MPI_WIN_NULL;
    }
    cst.seg_cap = 0;
    cst.base = nullptr;
    cst.toggle = 0;
    cst.cached_size = size;
    MPI_Comm sh = MPI_COMM_NULL;
    MPI_Comm_split_type(ModelComm(), MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &sh);
    int ns = 0;
    MPI_Comm_size(sh, &ns);
    MPI_Comm_free(&sh);
    cst.shared_ok = (ns == size) ? 1 : 0;
  }
  const std::size_t max_lon =
      static_cast<std::size_t>((nlonp4 + ntask_lon - 1) / ntask_lon + 1);
  const std::size_t max_lat =
      static_cast<std::size_t>((nlat + ntask_lat - 1) / ntask_lat + 1);
  const std::size_t seg_need =
      static_cast<std::size_t>(nlev) * std::max(max_lon, max_lat);
  if (cst.shared_ok == 1 &&
      (cst.win == MPI_WIN_NULL || seg_need > cst.seg_cap)) {
    if (cst.win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(cst.win);
      MPI_Win_free(&cst.win);
      cst.win = MPI_WIN_NULL;
    }
    const std::size_t total = static_cast<std::size_t>(size) * 4 * 5 * seg_need;
    MPI_Aint bytes =
        (rank == 0) ? static_cast<MPI_Aint>(total * sizeof(double)) : 0;
    double* local = nullptr;
    if (MPI_Win_allocate_shared(bytes, static_cast<int>(sizeof(double)),
                                MPI_INFO_NULL, ModelComm(), &local,
                                &cst.win) != MPI_SUCCESS) {
      cst.shared_ok = 0;
    } else {
      MPI_Aint sz = 0;
      int disp = 0;
      void* q = nullptr;
      MPI_Win_shared_query(cst.win, 0, &sz, &disp, &q);
      cst.base = static_cast<double*>(q);
      MPI_Win_lock_all(0, cst.win);
      cst.seg_cap = seg_need;
    }
  }
  if (cst.shared_ok != 1) {
    ExchangePoleHalos3d(grid, domain, ntask_lon, ntask_lat, {field});
    ExchangeHalo3d(grid, domain, ntask_lon, ntask_lat, {field});
    return;
  }

  cst.toggle = (cst.toggle + 1) & 3;
  const int slot = cst.toggle;
  const std::size_t seg = cst.seg_cap;
  const std::size_t per_rank = 4 * 5 * seg;
  auto seg_ptr = [&](int r, int dir) -> double* {
    return cst.base + static_cast<std::size_t>(r) * per_rank +
           static_cast<std::size_t>(slot * 5 + dir) * seg;
  };

  const int south =
      (domain.RankLat() == 0)
          ? MPI_PROC_NULL
          : RankOf(domain.RankLon(), domain.RankLat() - 1, ntask_lon);
  const int north =
      (domain.RankLat() + 1 == ntask_lat)
          ? MPI_PROC_NULL
          : RankOf(domain.RankLon(), domain.RankLat() + 1, ntask_lon);
  const int west =
      (domain.RankLon() == 0)
          ? MPI_PROC_NULL
          : RankOf(domain.RankLon() - 1, domain.RankLat(), ntask_lon);
  const int east =
      (domain.RankLon() + 1 == ntask_lon)
          ? MPI_PROC_NULL
          : RankOf(domain.RankLon() + 1, domain.RankLat(), ntask_lon);
  const bool south_edge = (domain.RankLat() == 0);
  const bool north_edge = (domain.RankLat() + 1 == ntask_lat);

  if (south != MPI_PROC_NULL) {
    double* dst = seg_ptr(south, 1);
    for (int i = i0; i <= i1; ++i) {
      std::memcpy(dst, field->ColumnK(1, nlev, i, j0).data(), col_bytes);
      dst += nlev;
    }
  }
  if (north != MPI_PROC_NULL) {
    double* dst = seg_ptr(north, 0);
    for (int i = i0; i <= i1; ++i) {
      std::memcpy(dst, field->ColumnK(1, nlev, i, j1).data(), col_bytes);
      dst += nlev;
    }
  }
  if (west != MPI_PROC_NULL) {
    double* dst = seg_ptr(west, 3);
    for (int j = j0; j <= j1; ++j) {
      std::memcpy(dst, field->ColumnK(1, nlev, i0, j).data(), col_bytes);
      dst += nlev;
    }
  }
  if (east != MPI_PROC_NULL) {
    double* dst = seg_ptr(east, 2);
    for (int j = j0; j <= j1; ++j) {
      std::memcpy(dst, field->ColumnK(1, nlev, i1, j).data(), col_bytes);
      dst += nlev;
    }
  }
  // 极带把极行（南 j=1，北 j=nlat）写进自己的 dir=4 供同行对跖秩直读。
  if (south_edge) {
    double* dst = seg_ptr(rank, 4);
    for (int i = i0; i <= i1; ++i) {
      std::memcpy(dst, field->ColumnK(1, nlev, i, 1).data(), col_bytes);
      dst += nlev;
    }
  }
  if (north_edge && !south_edge) {
    double* dst = seg_ptr(rank, 4);
    for (int i = i0; i <= i1; ++i) {
      std::memcpy(dst, field->ColumnK(1, nlev, i, nlat).data(), col_bytes);
      dst += nlev;
    }
  }

  MPI_Win_sync(cst.win);

  char sig = 0;
  static thread_local std::vector<MPI_Request> reqs;
  reqs.clear();
  auto post_pair = [&](int peer, int send_tag, int recv_tag) {
    if (peer == MPI_PROC_NULL) return;
    MPI_Request r1, r2;
    MPI_Isend(&sig, 0, MPI_BYTE, peer, send_tag, ModelComm(), &r1);
    MPI_Irecv(&sig, 0, MPI_BYTE, peer, recv_tag, ModelComm(), &r2);
    reqs.push_back(r1);
    reqs.push_back(r2);
  };
  post_pair(south, 71, 72);
  post_pair(north, 72, 71);
  post_pair(west, 73, 74);
  post_pair(east, 74, 73);
  if (south_edge || north_edge) {
    for (int rl = 0; rl < ntask_lon; ++rl) {
      if (rl == domain.RankLon()) continue;
      const int peer = RankOf(rl, domain.RankLat(), ntask_lon);
      post_pair(peer, 75, 75);
    }
  }
  if (!reqs.empty()) {
    MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(),
                MPI_STATUSES_IGNORE);
  }
  MPI_Win_sync(cst.win);

  if (j0 != 1) {
    const double* src = seg_ptr(rank, 0);
    for (int i = i0; i <= i1; ++i) {
      std::memcpy(field->ColumnK(1, nlev, i, j0 - 1).data(), src, col_bytes);
      src += nlev;
    }
  }
  if (j1 != nlat) {
    const double* src = seg_ptr(rank, 1);
    for (int i = i0; i <= i1; ++i) {
      std::memcpy(field->ColumnK(1, nlev, i, j1 + 1).data(), src, col_bytes);
      src += nlev;
    }
  }
  if (i0 != 1) {
    const double* src = seg_ptr(rank, 2);
    for (int j = j0; j <= j1; ++j) {
      std::memcpy(field->ColumnK(1, nlev, i0 - 1, j).data(), src, col_bytes);
      src += nlev;
    }
  }
  if (i1 != nlonp4) {
    const double* src = seg_ptr(rank, 3);
    for (int j = j0; j <= j1; ++j) {
      std::memcpy(field->ColumnK(1, nlev, i1 + 1, j).data(), src, col_bytes);
      src += nlev;
    }
  }
  if (south_edge) {
    for (int i = i0; i <= i1; ++i) {
      const PolarSource ps = PolarSourceOf(i, nlonp4, ntask_lon);
      const int src_rank = RankOf(ps.rank_lon, domain.RankLat(), ntask_lon);
      const double* src = seg_ptr(src_rank, 4) +
                          static_cast<std::size_t>(ps.lon - ps.origin) * nlev;
      std::memcpy(field->ColumnK(1, nlev, i, 0).data(), src, col_bytes);
    }
  }
  if (north_edge) {
    if (south_edge) {
      // ntask_lat == 1 且 ntask_lon > 1 罕见情形：再走一次极行。
      const MPI_Comm row = RowComm(domain, ntask_lon, ntask_lat);
      FillPoleRows(grid, domain, row, ntask_lon, nlat - 1, nlat + 2, nlat + 1,
                   {field});
    } else {
      for (int i = i0; i <= i1; ++i) {
        const PolarSource ps = PolarSourceOf(i, nlonp4, ntask_lon);
        const int src_rank = RankOf(ps.rank_lon, domain.RankLat(), ntask_lon);
        const double* src = seg_ptr(src_rank, 4) +
                            static_cast<std::size_t>(ps.lon - ps.origin) * nlev;
        std::memcpy(field->ColumnK(1, nlev, i, nlat + 1).data(), src,
                    col_bytes);
      }
    }
  }
}

void ExchangePoleAndHalo3d(const Grid& grid, const Domain& domain,
                           int ntask_lon, int ntask_lat,
                           std::initializer_list<Field<3>*> fields) {
  int size = 1, rank = 0;
  LocalComm(&size, &rank);
  const int nlev = grid.Nlevp1();
  const int i0 = domain.Lon0(), i1 = domain.Lon1();
  const int j0 = domain.Lat0(), j1 = domain.Lat1();
  const int nlonp4 = grid.Nlonp4();
  const int nlat = grid.Nlat();
  const bool south_edge = (domain.RankLat() == 0);
  const bool north_edge = (domain.RankLat() + 1 == ntask_lat);

  if (size <= 1 || ntask_lat <= 1) {
    ExchangePoleHalos3d(grid, domain, ntask_lon, ntask_lat, fields);
    ExchangeHalo3d(grid, domain, ntask_lon, ntask_lat, fields);
    return;
  }

  // 同节点共享内存：把极行（南 1,2 / 北 nlat-1,nlat）与 ±2 纬向发送同时写进共享窗口，
  // 用一次 MPI_Waitall 同时完成极行与纬向握手，省掉极行独立 MPI_Barrier(row)。
  const std::size_t nfields = fields.size();
  const std::size_t max_lon =
      static_cast<std::size_t>((nlonp4 + ntask_lon - 1) / ntask_lon + 1);
  const std::size_t max_lat =
      static_cast<std::size_t>((nlat + ntask_lat - 1) / ntask_lat + 5);
  const std::size_t per_dir_need =
      static_cast<std::size_t>(nlev) * std::max(max_lon, max_lat) * 2 * nfields;

  // 借用独立共享窗口（每 rank 3 段 × 4 槽：0=from_south, 1=from_north, 2=pole_rows）。
  struct PoleLatSharedState {
    MPI_Win win = MPI_WIN_NULL;
    std::size_t seg_cap = 0;
    int cached_size = -1;
    int shared_ok = -1;
    int toggle = 0;
    double* base = nullptr;
  };
  static PoleLatSharedState plst;
  if (plst.shared_ok < 0 || plst.cached_size != size) {
    if (plst.win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(plst.win);
      MPI_Win_free(&plst.win);
      plst.win = MPI_WIN_NULL;
    }
    plst.seg_cap = 0;
    plst.base = nullptr;
    plst.toggle = 0;
    plst.cached_size = size;
    MPI_Comm sh = MPI_COMM_NULL;
    MPI_Comm_split_type(ModelComm(), MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &sh);
    int ns = 0;
    MPI_Comm_size(sh, &ns);
    MPI_Comm_free(&sh);
    plst.shared_ok = (ns == size) ? 1 : 0;
  }
  if (plst.shared_ok == 1 &&
      (plst.win == MPI_WIN_NULL || per_dir_need > plst.seg_cap)) {
    if (plst.win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(plst.win);
      MPI_Win_free(&plst.win);
      plst.win = MPI_WIN_NULL;
    }
    const std::size_t total =
        static_cast<std::size_t>(size) * 4 * 3 * per_dir_need;
    MPI_Aint bytes =
        (rank == 0) ? static_cast<MPI_Aint>(total * sizeof(double)) : 0;
    double* local = nullptr;
    if (MPI_Win_allocate_shared(bytes, static_cast<int>(sizeof(double)),
                                MPI_INFO_NULL, ModelComm(), &local,
                                &plst.win) != MPI_SUCCESS) {
      plst.shared_ok = 0;
    } else {
      MPI_Aint sz = 0;
      int disp = 0;
      void* q = nullptr;
      MPI_Win_shared_query(plst.win, 0, &sz, &disp, &q);
      plst.base = static_cast<double*>(q);
      MPI_Win_lock_all(0, plst.win);
      plst.seg_cap = per_dir_need;
    }
  }
  if (plst.shared_ok != 1) {
    ExchangePoleHalos3d(grid, domain, ntask_lon, ntask_lat, fields);
    ExchangeHalo3d(grid, domain, ntask_lon, ntask_lat, fields);
    return;
  }

  plst.toggle = (plst.toggle + 1) & 3;
  const int slot = plst.toggle;
  const std::size_t seg = plst.seg_cap;
  const std::size_t per_rank = 4 * 3 * seg;
  auto seg_ptr = [&](int r, int dir) -> double* {
    return plst.base + static_cast<std::size_t>(r) * per_rank +
           static_cast<std::size_t>(slot * 3 + dir) * seg;
  };
  const std::size_t col_bytes = static_cast<std::size_t>(nlev) * sizeof(double);

  const int south =
      south_edge ? MPI_PROC_NULL
                 : RankOf(domain.RankLon(), domain.RankLat() - 1, ntask_lon);
  const int north =
      north_edge ? MPI_PROC_NULL
                 : RankOf(domain.RankLon(), domain.RankLat() + 1, ntask_lon);

  auto pack_lat = [&](double* dst, int j_first) {
    for (Field<3>* field : fields) {
      for (int s = 0; s < 2; ++s) {
        for (int i = i0; i <= i1; ++i) {
          std::memcpy(dst, field->ColumnK(1, nlev, i, j_first + s).data(),
                      col_bytes);
          dst += nlev;
        }
      }
    }
  };
  if (south != MPI_PROC_NULL) pack_lat(seg_ptr(south, 1), j0);
  if (north != MPI_PROC_NULL) pack_lat(seg_ptr(north, 0), j1 - 1);
  if (south_edge || north_edge) {
    const int src_j0 = south_edge ? 1 : (nlat - 1);
    double* dst = seg_ptr(rank, 2);
    for (Field<3>* field : fields) {
      for (int i = i0; i <= i1; ++i) {
        std::memcpy(dst, field->ColumnK(1, nlev, i, src_j0).data(), col_bytes);
        dst += nlev;
        std::memcpy(dst, field->ColumnK(1, nlev, i, src_j0 + 1).data(),
                    col_bytes);
        dst += nlev;
      }
    }
  }

  MPI_Win_sync(plst.win);

  char sig = 0;
  static thread_local std::vector<MPI_Request> reqs;
  reqs.clear();
  auto post_pair = [&](int peer, int send_tag, int recv_tag) {
    if (peer == MPI_PROC_NULL) return;
    MPI_Request r1, r2;
    MPI_Isend(&sig, 0, MPI_BYTE, peer, send_tag, ModelComm(), &r1);
    MPI_Irecv(&sig, 0, MPI_BYTE, peer, recv_tag, ModelComm(), &r2);
    reqs.push_back(r1);
    reqs.push_back(r2);
  };
  post_pair(south, 81, 82);
  post_pair(north, 82, 81);
  if (south_edge || north_edge) {
    for (int rl = 0; rl < ntask_lon; ++rl) {
      if (rl == domain.RankLon()) continue;
      post_pair(RankOf(rl, domain.RankLat(), ntask_lon), 83, 83);
    }
  }
  if (!reqs.empty()) {
    MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(),
                MPI_STATUSES_IGNORE);
  }
  MPI_Win_sync(plst.win);

  auto unpack_lat = [&](const double* src, int j_first) {
    for (Field<3>* field : fields) {
      for (int s = 0; s < 2; ++s) {
        for (int i = i0; i <= i1; ++i) {
          std::memcpy(field->ColumnK(1, nlev, i, j_first + s).data(), src,
                      col_bytes);
          src += nlev;
        }
      }
    }
  };
  if (j0 != 1) unpack_lat(seg_ptr(rank, 0), j0 - 2);
  if (j1 != nlat) unpack_lat(seg_ptr(rank, 1), j1 + 1);
  if (south_edge || north_edge) {
    const int dest_first = south_edge ? 0 : (nlat + 2);
    const int dest_second = south_edge ? -1 : (nlat + 1);
    int field_index = 0;
    for (Field<3>* field : fields) {
      for (int i = i0; i <= i1; ++i) {
        const PolarSource ps = PolarSourceOf(i, nlonp4, ntask_lon);
        const int src_rank = RankOf(ps.rank_lon, domain.RankLat(), ntask_lon);
        const int i_local = ps.lon - ps.origin;
        const double* base =
            seg_ptr(src_rank, 2) +
            static_cast<std::size_t>((field_index * ps.count + i_local) * 2) *
                nlev;
        std::memcpy(field->ColumnK(1, nlev, i, dest_first).data(), base,
                    col_bytes);
        std::memcpy(field->ColumnK(1, nlev, i, dest_second).data(), base + nlev,
                    col_bytes);
      }
      ++field_index;
    }
  }

  // 经向交换（含角点与极行，lat0-2..lat1+2）。
  ExchangeLons(grid, domain, ntask_lon, ntask_lat, fields);
}

void ExchangeLonsOnly3d(const Grid& grid, const Domain& domain, int ntask_lon,
                        int ntask_lat,
                        std::initializer_list<Field<3>*> fields) {
  if (ntask_lon == 1) return;
  const int west = domain.RankLon() == 0 ? MPI_PROC_NULL
                                         : RankOf(domain.RankLon() - 1,
                                                  domain.RankLat(), ntask_lon);
  const int east =
      domain.RankLon() + 1 == ntask_lon
          ? MPI_PROC_NULL
          : RankOf(domain.RankLon() + 1, domain.RankLat(), ntask_lon);
  const int nlev = grid.Nlevp1();
  const int j0 = domain.Lat0();
  const int j1 = domain.Lat1();
  const std::size_t max_lon =
      static_cast<std::size_t>((grid.Nlonp4() + ntask_lon - 1) / ntask_lon + 1);
  const std::size_t max_lat =
      static_cast<std::size_t>((grid.Nlat() + ntask_lat - 1) / ntask_lat + 5);
  const std::size_t per_dir_need = static_cast<std::size_t>(nlev) *
                                   std::max(max_lon, max_lat) * 2 *
                                   fields.size();
  int size = 1, rank = 0;
  LocalComm(&size, &rank);
  int slot_idx = 0;
  std::size_t per_dir = 0;
  MPI_Win win = MPI_WIN_NULL;
  if (double* sh = DiagHaloSharedBase(per_dir_need, size, rank, &slot_idx,
                                      &per_dir, &win);
      sh != nullptr) {
    const std::size_t per_rank = per_dir * 8;
    auto slot_ptr = [&](int r, int dir) -> double* {
      return sh + static_cast<std::size_t>(r) * per_rank +
             static_cast<std::size_t>(slot_idx * 2 + dir) * per_dir;
    };
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    auto pack_into = [&](double* dst, int i_first) {
      for (Field<3>* field : fields) {
        for (int s = 0; s < 2; ++s) {
          for (int j = j0; j <= j1; ++j) {
            std::memcpy(dst, field->ColumnK(1, nlev, i_first + s, j).data(),
                        col_bytes);
            dst += nlev;
          }
        }
      }
    };
    auto unpack_from = [&](const double* src, int i_first) {
      for (Field<3>* field : fields) {
        for (int s = 0; s < 2; ++s) {
          for (int j = j0; j <= j1; ++j) {
            std::memcpy(field->ColumnK(1, nlev, i_first + s, j).data(), src,
                        col_bytes);
            src += nlev;
          }
        }
      }
    };
    if (west != MPI_PROC_NULL) pack_into(slot_ptr(west, 1), domain.Lon0());
    if (east != MPI_PROC_NULL) pack_into(slot_ptr(east, 0), domain.Lon1() - 1);
    MPI_Win_sync(win);
    char sig = 0;
    MPI_Request lon_reqs[4];
    MPI_Isend(&sig, 0, MPI_BYTE, west, 53, ModelComm(), &lon_reqs[0]);
    MPI_Irecv(&sig, 0, MPI_BYTE, east, 53, ModelComm(), &lon_reqs[1]);
    MPI_Isend(&sig, 0, MPI_BYTE, east, 54, ModelComm(), &lon_reqs[2]);
    MPI_Irecv(&sig, 0, MPI_BYTE, west, 54, ModelComm(), &lon_reqs[3]);
    MPI_Waitall(4, lon_reqs, MPI_STATUSES_IGNORE);
    MPI_Win_sync(win);
    if (domain.Lon0() != 1) unpack_from(slot_ptr(rank, 0), domain.Lon0() - 2);
    if (domain.Lon1() != grid.Nlonp4()) {
      unpack_from(slot_ptr(rank, 1), domain.Lon1() + 1);
    }
    return;
  }
  ExchangeLons(grid, domain, ntask_lon, ntask_lat, fields);
}

void PeriodicLons3dBatch(const Grid& grid, const Domain& domain, int ntask_lon,
                         int lev0, int lev1, int lat0, int lat1,
                         std::initializer_list<Field<3>*> fields) {
  const int nlon = grid.Nlon();
  const int nlonp4 = grid.Nlonp4();
  const int nlev = lev1 - lev0 + 1;
  const std::size_t col_bytes = static_cast<std::size_t>(nlev) * sizeof(double);
  if (ntask_lon == 1) {
    for (Field<3>* field : fields) {
      for (int j = lat0; j <= lat1; ++j) {
        std::memcpy(field->ColumnK(lev0, lev1, 1, j).data(),
                    field->ColumnK(lev0, lev1, nlon + 1, j).data(), col_bytes);
        std::memcpy(field->ColumnK(lev0, lev1, 2, j).data(),
                    field->ColumnK(lev0, lev1, nlon + 2, j).data(), col_bytes);
        std::memcpy(field->ColumnK(lev0, lev1, nlonp4 - 1, j).data(),
                    field->ColumnK(lev0, lev1, 3, j).data(), col_bytes);
        std::memcpy(field->ColumnK(lev0, lev1, nlonp4, j).data(),
                    field->ColumnK(lev0, lev1, 4, j).data(), col_bytes);
      }
    }
    return;
  }
  if (domain.RankLon() != 0 && domain.RankLon() + 1 != ntask_lon) {
    return;
  }
  const bool west = domain.RankLon() == 0;
  const int peer =
      RankOf(west ? ntask_lon - 1 : 0, domain.RankLat(), ntask_lon);
  const int send_first = west ? domain.Lon0() + 2 : domain.Lon1() - 3;
  const int recv_first = west ? domain.Lon0() : domain.Lon1() - 1;
  const int count =
      nlev * (lat1 - lat0 + 1) * 2 * static_cast<int>(fields.size());
  static thread_local std::vector<double> send_buf, recv_buf;
  send_buf.resize(static_cast<std::size_t>(count));
  recv_buf.resize(static_cast<std::size_t>(count));
  double* dst = send_buf.data();
  for (Field<3>* field : fields) {
    for (int slot = 0; slot < 2; ++slot) {
      for (int j = lat0; j <= lat1; ++j) {
        std::memcpy(dst,
                    field->ColumnK(lev0, lev1, send_first + slot, j).data(),
                    col_bytes);
        dst += nlev;
      }
    }
  }
  MPI_Sendrecv(send_buf.data(), count, MPI_DOUBLE, peer, 55, recv_buf.data(),
               count, MPI_DOUBLE, peer, 55, ModelComm(), MPI_STATUS_IGNORE);
  const double* src = recv_buf.data();
  for (Field<3>* field : fields) {
    for (int slot = 0; slot < 2; ++slot) {
      for (int j = lat0; j <= lat1; ++j) {
        std::memcpy(field->ColumnK(lev0, lev1, recv_first + slot, j).data(),
                    src, col_bytes);
        src += nlev;
      }
    }
  }
}

void PeriodicLons3d(const Grid& grid, const Domain& domain, int ntask_lon,
                    int lev0, int lev1, int lat0, int lat1, Field<3>* field) {
  PeriodicLons3dBatch(grid, domain, ntask_lon, lev0, lev1, lat0, lat1, {field});
}

void PeriodicLons2d(const Grid& grid, const Domain& domain, int ntask_lon,
                    int lat0, int lat1, Surface* surface) {
  PeriodicSwap(grid, domain, ntask_lon, 1, lat0, lat1,
               [&](int, int i, int j) -> double& { return (*surface)(i, j); });
}

}  // namespace tiegcm
