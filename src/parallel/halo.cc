#include "halo.h"

#include <mpi.h>

#include <algorithm>
#include <cstring>
#include <string_view>
#include <vector>

#include "local_comm.h"
#include "phase_timing.h"

namespace tiegcm {

// Four phases of FillHalos (TIEGCM_PHASE_TIMING=1). At np16, the three halo calls
// (halo1/halo2/halo in prep and oplus) total ~0.09 s/step; splitting them identifies
// whether the cost is in pole, lat, lon, or periodic columns.
PhaseProbe g_halo_probe("halo", {"pole", "lat", "lon", "periodic"});

namespace {

struct NamedField {
  const char* name;
  Field<4>* field;
  double pole_sign;
};

// Communicator for tasks sharing the same latitude band, used by the two polar passes.
// Previously each FillHalos call created a new communicator via MPI_Comm_split and freed it
// (3 FillHalos * 16 ranks = 96 comm creates/frees per step at np16), which dominated the
// 0.010 s/call cost of [halo] pole (pack + one Allgather + one Allgatherv move only 1.2/4.7 MB).
// Since decomposition is fixed within a run, cache by (ntask_lon, ntask_lat) and free/rebuild on change.
MPI_Comm RowComm(const Domain& domain, const int ntask_lon,
                 const int ntask_lat) {
  static MPI_Comm row = MPI_COMM_NULL;
  static int cached_lon = 0;
  static int cached_lat = 0;
  if (row == MPI_COMM_NULL || cached_lon != ntask_lon ||
      cached_lat != ntask_lat) {
    if (row != MPI_COMM_NULL) MPI_Comm_free(&row);
    MPI_Comm_split(ModelComm(), domain.RankLat(), domain.RankLon(), &row);
    cached_lon = ntask_lon;
    cached_lat = ntask_lat;
  }
  return row;
}

struct Pole4SharedState {
  MPI_Win win = MPI_WIN_NULL;
  MPI_Comm comm = MPI_COMM_NULL;
  std::size_t cap_doubles = 0;
  int shared_ok = -1;
  int toggle = 0;
  double* base = nullptr;
};

double* Pole4SharedBuf(MPI_Comm row_comm, std::size_t slot_doubles,
                       MPI_Win* out_win) {
  static Pole4SharedState st;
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
  return st.base + static_cast<std::size_t>(st.toggle) * (st.cap_doubles / 2);
}

struct Halo4SharedState {
  MPI_Win win = MPI_WIN_NULL;
  std::size_t per_dir_cap = 0;
  int cached_size = -1;
  int shared_ok = -1;
  int toggle = 0;
  int per_toggle = 0;
  double* base = nullptr;
};

Halo4SharedState& GetHalo4Shared() {
  static Halo4SharedState st;
  return st;
}

double* Halo4SharedBase(std::size_t per_dir, int size, int rank,
                        std::size_t* out_per_dir, MPI_Win* out_win) {
  Halo4SharedState& st = GetHalo4Shared();
  if (st.shared_ok < 0 || st.cached_size != size) {
    if (st.win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(st.win);
      MPI_Win_free(&st.win);
      st.win = MPI_WIN_NULL;
    }
    st.per_dir_cap = 0;
    st.base = nullptr;
    st.toggle = 0;
    st.per_toggle = 0;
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
    const std::size_t per_rank = per_dir * 10;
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
  *out_per_dir = st.per_dir_cap;
  *out_win = st.win;
  return st.base;
}

std::size_t Halo4PerDirNeed(const Grid& grid, int ntask_lon, int ntask_lat,
                            std::size_t nfields) {
  const std::size_t max_lon =
      static_cast<std::size_t>((grid.Nlonp4() + ntask_lon - 1) / ntask_lon + 1);
  const std::size_t max_lat =
      static_cast<std::size_t>((grid.Nlat() + ntask_lat - 1) / ntask_lat + 5);
  return static_cast<std::size_t>(grid.Nlevp1()) * std::max(max_lon, max_lat) *
         2 * std::max<std::size_t>(nfields, 36);
}

void CopyColumnRaw(const Field<4>& field, int time_level, int lon, int j0,
                   int j1, int nlev, double* dst) {
  const std::size_t col_bytes = static_cast<std::size_t>(nlev) * sizeof(double);
  for (int j = j0; j <= j1; ++j) {
    std::memcpy(dst, field.ColumnK(1, nlev, lon, j, time_level).data(),
                col_bytes);
    dst += nlev;
  }
}

void WriteColumnRaw(Field<4>* field, int time_level, int lon, int j0, int j1,
                    int nlev, const double* src) {
  const std::size_t col_bytes = static_cast<std::size_t>(nlev) * sizeof(double);
  for (int j = j0; j <= j1; ++j) {
    std::memcpy(field->ColumnK(1, nlev, lon, j, time_level).data(), src,
                col_bytes);
    src += nlev;
  }
}

void FieldsOfInto(State* state, std::vector<NamedField>* out) {
  static constexpr const char* names[36] = {
      "TN",    "UN",     "VN",      "O2",    "O1",    "HE",
      "OP",    "N2D",    "N4S",     "NO",    "AR",    "TI",
      "TE",    "NE",     "OMEGA",   "O2P",   "Z",     "POTEN",
      "TN_NM", "UN_NM",  "VN_NM",   "O2_NM", "O1_NM", "HE_NM",
      "OP_NM", "N2D_NM", "N4S_NM",  "NO_NM", "AR_NM", "MBAR",
      "BARM",  "XNMBAR", "XNMBARI", "SCHT",  "SCHTI", "VC"};
  static constexpr double signs[36] = {1, -1, -1, 1, 1, 1, 1, 0,  1,  1, 1, 1,
                                       1, 0,  1,  0, 1, 1, 1, -1, -1, 1, 1, 1,
                                       1, 1,  1,  1, 1, 1, 1, 1,  1,  1, 1, 1};
  Field<4>* fields[36] = {
      &state->tn,      &state->un,     &state->vn,     &state->o2,
      &state->o1,      &state->he,     &state->op,     &state->n2d,
      &state->n4s,     &state->no,     &state->ar,     &state->ti,
      &state->te,      &state->ne,     &state->omega,  &state->o2p,
      &state->z,       &state->poten,  &state->tn_nm,  &state->un_nm,
      &state->vn_nm,   &state->o2_nm,  &state->o1_nm,  &state->he_nm,
      &state->op_nm,   &state->n2d_nm, &state->n4s_nm, &state->no_nm,
      &state->ar_nm,   &state->mbar,   &state->barm,   &state->xnmbar,
      &state->xnmbari, &state->scht,   &state->schti,  &state->vc};
  out->resize(36);
  for (int i = 0; i < 36; ++i) {
    (*out)[static_cast<std::size_t>(i)] = {names[i], fields[i], signs[i]};
  }
}

int RankOf(int rank_lon, int rank_lat, int ntask_lon) {
  return rank_lat * ntask_lon + rank_lon;
}

void CopyColumn(const Field<4>& field, int time_level, int lon, int j0, int j1,
                int nlev, std::vector<double>* packed, int* cursor) {
  const std::size_t col_bytes = static_cast<std::size_t>(nlev) * sizeof(double);
  double* dst = packed->data() + *cursor;
  for (int j = j0; j <= j1; ++j) {
    std::memcpy(dst, field.ColumnK(1, nlev, lon, j, time_level).data(),
                col_bytes);
    dst += nlev;
  }
  *cursor += nlev * (j1 - j0 + 1);
}

void WriteColumn(Field<4>* field, int time_level, int lon, int j0, int j1,
                 int nlev, const std::vector<double>& packed, int* cursor) {
  const std::size_t col_bytes = static_cast<std::size_t>(nlev) * sizeof(double);
  const double* src = packed.data() + *cursor;
  for (int j = j0; j <= j1; ++j) {
    std::memcpy(field->ColumnK(1, nlev, lon, j, time_level).data(), src,
                col_bytes);
    src += nlev;
  }
  *cursor += nlev * (j1 - j0 + 1);
}

void ExchangeLongitude(const Grid& grid, const Domain& domain, int ntask_lon,
                       int ntask_lat, int time_level,
                       std::vector<NamedField>* fields) {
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
  const int j0 = domain.Lat0() - 2;
  const int j1 = domain.Lat1() + 2;
  const int nlev = grid.Nlevp1();
  const int per_column = nlev * (j1 - j0 + 1);

  int size = 1, rank = 0;
  LocalComm(&size, &rank);
  std::size_t per_dir = 0;
  MPI_Win win = MPI_WIN_NULL;
  if (double* sh = Halo4SharedBase(
          Halo4PerDirNeed(grid, ntask_lon, ntask_lat, fields->size()), size,
          rank, &per_dir, &win);
      sh != nullptr) {
    Halo4SharedState& st = GetHalo4Shared();
    st.toggle = (st.toggle + 1) & 3;
    const int slot_idx = st.toggle;
    const std::size_t per_rank = per_dir * 10;
    auto slot_ptr = [&](int r, int dir) -> double* {
      return sh + static_cast<std::size_t>(r) * per_rank +
             static_cast<std::size_t>(slot_idx * 2 + dir) * per_dir;
    };
    if (west != MPI_PROC_NULL) {
      double* dst = slot_ptr(west, 1);
      for (const NamedField& named : *fields) {
        CopyColumnRaw(*named.field, time_level, domain.Lon0(), j0, j1, nlev,
                      dst);
        dst += per_column;
        CopyColumnRaw(*named.field, time_level, domain.Lon0() + 1, j0, j1, nlev,
                      dst);
        dst += per_column;
      }
    }
    if (east != MPI_PROC_NULL) {
      double* dst = slot_ptr(east, 0);
      for (const NamedField& named : *fields) {
        CopyColumnRaw(*named.field, time_level, domain.Lon1() - 1, j0, j1, nlev,
                      dst);
        dst += per_column;
        CopyColumnRaw(*named.field, time_level, domain.Lon1(), j0, j1, nlev,
                      dst);
        dst += per_column;
      }
    }
    MPI_Win_sync(win);
    char sig = 0;
    MPI_Request lon_reqs[4];
    MPI_Isend(&sig, 0, MPI_BYTE, west, 21, ModelComm(), &lon_reqs[0]);
    MPI_Irecv(&sig, 0, MPI_BYTE, east, 21, ModelComm(), &lon_reqs[1]);
    MPI_Isend(&sig, 0, MPI_BYTE, east, 22, ModelComm(), &lon_reqs[2]);
    MPI_Irecv(&sig, 0, MPI_BYTE, west, 22, ModelComm(), &lon_reqs[3]);
    MPI_Waitall(4, lon_reqs, MPI_STATUSES_IGNORE);
    MPI_Win_sync(win);
    if (west != MPI_PROC_NULL) {
      const double* src = slot_ptr(rank, 0);
      for (NamedField& named : *fields) {
        WriteColumnRaw(named.field, time_level, domain.Lon0() - 2, j0, j1, nlev,
                       src);
        src += per_column;
        WriteColumnRaw(named.field, time_level, domain.Lon0() - 1, j0, j1, nlev,
                       src);
        src += per_column;
      }
    }
    if (east != MPI_PROC_NULL) {
      const double* src = slot_ptr(rank, 1);
      for (NamedField& named : *fields) {
        WriteColumnRaw(named.field, time_level, domain.Lon1() + 1, j0, j1, nlev,
                       src);
        src += per_column;
        WriteColumnRaw(named.field, time_level, domain.Lon1() + 2, j0, j1, nlev,
                       src);
        src += per_column;
      }
    }
    return;
  }

  const int count = per_column * 2 * static_cast<int>(fields->size());
  // Reuse packing buffers across steps. At np=16 with 36 fields each buffer is 0.6 MB;
  // four exchanges per call would otherwise allocate and zero-initialize several MB of fresh
  // pages, only for every entry to be overwritten by packing (same overhead as measured on
  // magpres in doc 20 §6.52). resize only zero-fills when growing, touching zero bytes otherwise.
  static thread_local std::vector<double> send_west, send_east, recv_west,
      recv_east;
  send_west.resize(static_cast<size_t>(count));
  send_east.resize(static_cast<size_t>(count));
  recv_west.resize(static_cast<size_t>(count));
  recv_east.resize(static_cast<size_t>(count));
  int cursor = 0;
  for (const NamedField& named : *fields) {
    CopyColumn(*named.field, time_level, domain.Lon0(), j0, j1, nlev,
               &send_west, &cursor);
    CopyColumn(*named.field, time_level, domain.Lon0() + 1, j0, j1, nlev,
               &send_west, &cursor);
  }
  cursor = 0;
  for (const NamedField& named : *fields) {
    CopyColumn(*named.field, time_level, domain.Lon1() - 1, j0, j1, nlev,
               &send_east, &cursor);
    CopyColumn(*named.field, time_level, domain.Lon1(), j0, j1, nlev,
               &send_east, &cursor);
  }
  MPI_Request lon_reqs[4];
  MPI_Isend(send_west.data(), count, MPI_DOUBLE, west, 21, ModelComm(),
            &lon_reqs[0]);
  MPI_Irecv(recv_east.data(), count, MPI_DOUBLE, east, 21, ModelComm(),
            &lon_reqs[1]);
  MPI_Isend(send_east.data(), count, MPI_DOUBLE, east, 22, ModelComm(),
            &lon_reqs[2]);
  MPI_Irecv(recv_west.data(), count, MPI_DOUBLE, west, 22, ModelComm(),
            &lon_reqs[3]);
  MPI_Waitall(4, lon_reqs, MPI_STATUSES_IGNORE);
  if (west != MPI_PROC_NULL) {
    cursor = 0;
    for (NamedField& named : *fields) {
      WriteColumn(named.field, time_level, domain.Lon0() - 2, j0, j1, nlev,
                  recv_west, &cursor);
      WriteColumn(named.field, time_level, domain.Lon0() - 1, j0, j1, nlev,
                  recv_west, &cursor);
    }
  }
  if (east != MPI_PROC_NULL) {
    cursor = 0;
    for (NamedField& named : *fields) {
      WriteColumn(named.field, time_level, domain.Lon1() + 1, j0, j1, nlev,
                  recv_east, &cursor);
      WriteColumn(named.field, time_level, domain.Lon1() + 2, j0, j1, nlev,
                  recv_east, &cursor);
    }
  }
}

void ExchangeLatitude(const Grid& grid, const Domain& domain, int ntask_lon,
                      int ntask_lat, int time_level,
                      std::vector<NamedField>* fields) {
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
  const int i0 = domain.Lon0();
  const int i1 = domain.Lon1();
  const int nlev = grid.Nlevp1();
  const int per_row = nlev * (i1 - i0 + 1);

  int size = 1, rank = 0;
  LocalComm(&size, &rank);
  std::size_t per_dir = 0;
  MPI_Win win = MPI_WIN_NULL;
  if (double* sh = Halo4SharedBase(
          Halo4PerDirNeed(grid, ntask_lon, ntask_lat, fields->size()), size,
          rank, &per_dir, &win);
      sh != nullptr) {
    Halo4SharedState& st = GetHalo4Shared();
    st.toggle = (st.toggle + 1) & 3;
    const int slot_idx = st.toggle;
    const std::size_t per_rank = per_dir * 10;
    auto slot_ptr = [&](int r, int dir) -> double* {
      return sh + static_cast<std::size_t>(r) * per_rank +
             static_cast<std::size_t>(slot_idx * 2 + dir) * per_dir;
    };
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    auto pack_into = [&](double* dst, int j_first) {
      for (const NamedField& named : *fields) {
        for (int s = 0; s < 2; ++s) {
          for (int i = i0; i <= i1; ++i) {
            std::memcpy(
                dst,
                named.field->ColumnK(1, nlev, i, j_first + s, time_level)
                    .data(),
                col_bytes);
            dst += nlev;
          }
        }
      }
    };
    auto unpack_from = [&](const double* src, int j_first) {
      for (NamedField& named : *fields) {
        for (int s = 0; s < 2; ++s) {
          for (int i = i0; i <= i1; ++i) {
            std::memcpy(
                named.field->ColumnK(1, nlev, i, j_first + s, time_level)
                    .data(),
                src, col_bytes);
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
    MPI_Isend(&sig, 0, MPI_BYTE, south, 31, ModelComm(), &lat_reqs[0]);
    MPI_Irecv(&sig, 0, MPI_BYTE, north, 31, ModelComm(), &lat_reqs[1]);
    MPI_Isend(&sig, 0, MPI_BYTE, north, 32, ModelComm(), &lat_reqs[2]);
    MPI_Irecv(&sig, 0, MPI_BYTE, south, 32, ModelComm(), &lat_reqs[3]);
    MPI_Waitall(4, lat_reqs, MPI_STATUSES_IGNORE);
    MPI_Win_sync(win);
    if (domain.Lat0() != 1 && south != MPI_PROC_NULL) {
      unpack_from(slot_ptr(rank, 0), domain.Lat0() - 2);
    }
    if (domain.Lat1() != grid.Nlat() && north != MPI_PROC_NULL) {
      unpack_from(slot_ptr(rank, 1), domain.Lat1() + 1);
    }
    return;
  }

  const int count = per_row * 2 * static_cast<int>(fields->size());
  static thread_local std::vector<double> send_south, send_north, recv_south,
      recv_north;
  send_south.resize(static_cast<size_t>(count));
  send_north.resize(static_cast<size_t>(count));
  recv_south.resize(static_cast<size_t>(count));
  recv_north.resize(static_cast<size_t>(count));
  auto pack_rows = [&](std::vector<double>* packed, int j_first) {
    double* dst = packed->data();
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    for (const NamedField& named : *fields) {
      for (int slot = 0; slot < 2; ++slot) {
        for (int i = i0; i <= i1; ++i) {
          std::memcpy(
              dst,
              named.field->ColumnK(1, nlev, i, j_first + slot, time_level)
                  .data(),
              col_bytes);
          dst += nlev;
        }
      }
    }
  };
  auto unpack_rows = [&](const std::vector<double>& packed, int j_first) {
    const double* src = packed.data();
    const std::size_t col_bytes =
        static_cast<std::size_t>(nlev) * sizeof(double);
    for (NamedField& named : *fields) {
      for (int slot = 0; slot < 2; ++slot) {
        for (int i = i0; i <= i1; ++i) {
          std::memcpy(
              named.field->ColumnK(1, nlev, i, j_first + slot, time_level)
                  .data(),
              src, col_bytes);
          src += nlev;
        }
      }
    }
  };
  pack_rows(&send_south, domain.Lat0());
  pack_rows(&send_north, domain.Lat1() - 1);
  // Merge two sequential Sendrecvs into one Waitall: all four directions are in flight
  // simultaneously, saving one handshake latency. Byte counts, tags, and send/recv pairs
  // are verbatim identical => bit-identical; unpacking still runs after Wait.
  MPI_Request lat_reqs[4];
  MPI_Isend(send_south.data(), count, MPI_DOUBLE, south, 31, ModelComm(),
            &lat_reqs[0]);
  MPI_Irecv(recv_north.data(), count, MPI_DOUBLE, north, 31, ModelComm(),
            &lat_reqs[1]);
  MPI_Isend(send_north.data(), count, MPI_DOUBLE, north, 32, ModelComm(),
            &lat_reqs[2]);
  MPI_Irecv(recv_south.data(), count, MPI_DOUBLE, south, 32, ModelComm(),
            &lat_reqs[3]);
  MPI_Waitall(4, lat_reqs, MPI_STATUSES_IGNORE);
  if (domain.Lat0() != 1 && south != MPI_PROC_NULL) {
    unpack_rows(recv_south, domain.Lat0() - 2);
  }
  if (domain.Lat1() != grid.Nlat() && north != MPI_PROC_NULL) {
    unpack_rows(recv_north, domain.Lat1() + 1);
  }
}

void FillOnePole(const Grid& grid, const Domain& domain, MPI_Comm row,
                 int ntask_lon, int time_level, int source_j0, int dest_first,
                 int dest_second, std::vector<NamedField>* fields) {
  const int nlev = grid.Nlevp1();
  const int nowned = domain.Lon1() - domain.Lon0() + 1;
  const int nfields = static_cast<int>(fields->size());
  const int local_count = nfields * nowned * 2 * nlev;
  const std::size_t col_bytes = static_cast<std::size_t>(nlev) * sizeof(double);

  static thread_local std::vector<int> counts, displ;
  counts.resize(static_cast<size_t>(ntask_lon));
  displ.resize(static_cast<size_t>(ntask_lon));
  int total = 0;
  for (int rank = 0; rank < ntask_lon; ++rank) {
    const auto [l0, l1] = Distribute1d(1, grid.Nlonp4(), ntask_lon, rank);
    const int c = nfields * (l1 - l0 + 1) * 2 * nlev;
    counts[static_cast<size_t>(rank)] = c;
    displ[static_cast<size_t>(rank)] = total;
    total += c;
  }

  static thread_local std::vector<PolarSource> sources;
  sources.resize(static_cast<size_t>(nowned));
  for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
    sources[static_cast<size_t>(i - domain.Lon0())] =
        PolarSourceOf(i, grid.Nlonp4(), ntask_lon);
  }

  MPI_Win win = MPI_WIN_NULL;
  if (double* sh = Pole4SharedBuf(row, static_cast<std::size_t>(total), &win);
      sh != nullptr) {
    double* ldst = sh + displ[static_cast<size_t>(domain.RankLon())];
    for (const NamedField& named : *fields) {
      for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
        for (int slot = 0; slot < 2; ++slot) {
          std::memcpy(
              ldst,
              named.field->ColumnK(1, nlev, i, source_j0 + slot, time_level)
                  .data(),
              col_bytes);
          ldst += nlev;
        }
      }
    }
    MPI_Win_sync(win);
    MPI_Barrier(row);
    MPI_Win_sync(win);
    for (int field_index = 0; field_index < nfields; ++field_index) {
      NamedField& named = (*fields)[static_cast<size_t>(field_index)];
      if (named.pole_sign == 0.0) {
        continue;
      }
      const double ps = named.pole_sign;
      for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
        const PolarSource& src =
            sources[static_cast<size_t>(i - domain.Lon0())];
        const int i_local = src.lon - src.origin;
        const double* base = sh + displ[static_cast<size_t>(src.rank_lon)] +
                             ((field_index * src.count + i_local) * 2) * nlev;
        double* __restrict__ d0 =
            named.field->ColumnK(1, nlev, i, dest_first, time_level).data();
        double* __restrict__ d1 =
            named.field->ColumnK(1, nlev, i, dest_second, time_level).data();
        if (ps == 1.0) {
          std::memcpy(d0, base, col_bytes);
          std::memcpy(d1, base + nlev, col_bytes);
        } else {
          for (int k = 0; k < nlev; ++k) {
            d0[k] = base[k] * ps;
            d1[k] = base[nlev + k] * ps;
          }
        }
      }
    }
    return;
  }

  static thread_local std::vector<double> local;
  local.resize(static_cast<size_t>(local_count));
  double* ldst = local.data();
  for (const NamedField& named : *fields) {
    for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
      for (int slot = 0; slot < 2; ++slot) {
        std::memcpy(
            ldst,
            named.field->ColumnK(1, nlev, i, source_j0 + slot, time_level)
                .data(),
            col_bytes);
        ldst += nlev;
      }
    }
  }
  static thread_local std::vector<double> gathered;
  gathered.resize(static_cast<size_t>(total));
  MPI_Allgatherv(local.data(), local_count, MPI_DOUBLE, gathered.data(),
                 counts.data(), displ.data(), MPI_DOUBLE, row);

  for (int field_index = 0; field_index < nfields; ++field_index) {
    NamedField& named = (*fields)[static_cast<size_t>(field_index)];
    if (named.pole_sign == 0.0) {
      continue;
    }
    const double ps = named.pole_sign;
    for (int i = domain.Lon0(); i <= domain.Lon1(); ++i) {
      const PolarSource& src = sources[static_cast<size_t>(i - domain.Lon0())];
      const int i_local = src.lon - src.origin;
      const double* base = gathered.data() +
                           displ[static_cast<size_t>(src.rank_lon)] +
                           ((field_index * src.count + i_local) * 2) * nlev;
      double* __restrict__ d0 =
          named.field->ColumnK(1, nlev, i, dest_first, time_level).data();
      double* __restrict__ d1 =
          named.field->ColumnK(1, nlev, i, dest_second, time_level).data();
      if (ps == 1.0) {
        std::memcpy(d0, base, col_bytes);
        std::memcpy(d1, base + nlev, col_bytes);
      } else {
        for (int k = 0; k < nlev; ++k) {
          d0[k] = base[k] * ps;
          d1[k] = base[nlev + k] * ps;
        }
      }
    }
  }
}

void FillPole(const Grid& grid, const Domain& domain, int ntask_lon,
              int ntask_lat, int time_level, std::vector<NamedField>* fields) {
  const MPI_Comm row = RowComm(domain, ntask_lon, ntask_lat);
  if (domain.RankLat() == 0) {
    FillOnePole(grid, domain, row, ntask_lon, time_level, 1, 0, -1, fields);
  }
  if (domain.RankLat() + 1 == ntask_lat) {
    FillOnePole(grid, domain, row, ntask_lon, time_level, grid.Nlat() - 1,
                grid.Nlat() + 2, grid.Nlat() + 1, fields);
  }
}

void PeriodicLongitude(const Grid& grid, const Domain& domain, int ntask_lon,
                       int ntask_lat, int time_level,
                       std::vector<NamedField>* fields) {
  (void)ntask_lat;
  const int j0 = domain.Lat0() - 2;
  const int j1 = domain.Lat1() + 2;
  const int nlev = grid.Nlevp1();
  if (ntask_lon == 1) {
    for (NamedField& named : *fields) {
      for (int j = j0; j <= j1; ++j) {
        for (int k = 1; k <= nlev; ++k) {
          (*named.field)(k, 1, j, time_level) =
              (*named.field)(k, grid.Nlon() + 1, j, time_level);
          (*named.field)(k, 2, j, time_level) =
              (*named.field)(k, grid.Nlon() + 2, j, time_level);
          (*named.field)(k, grid.Nlonp4() - 1, j, time_level) =
              (*named.field)(k, 3, j, time_level);
          (*named.field)(k, grid.Nlonp4(), j, time_level) =
              (*named.field)(k, 4, j, time_level);
        }
      }
    }
    return;
  }
  if (domain.RankLon() != 0 && domain.RankLon() + 1 != ntask_lon) {
    return;
  }
  const int per_column = nlev * (j1 - j0 + 1);
  const bool west = domain.RankLon() == 0;
  const int peer =
      RankOf(west ? ntask_lon - 1 : 0, domain.RankLat(), ntask_lon);
  const int send0 = west ? domain.Lon0() + 2 : domain.Lon1() - 3;
  const int send1 = west ? domain.Lon0() + 3 : domain.Lon1() - 2;
  const int recv0 = west ? domain.Lon0() : domain.Lon1() - 1;
  const int recv1 = west ? domain.Lon0() + 1 : domain.Lon1();

  Halo4SharedState& st = GetHalo4Shared();
  if (st.shared_ok == 1 && st.win != MPI_WIN_NULL &&
      per_column * 2 * fields->size() <= st.per_dir_cap) {
    st.per_toggle ^= 1;
    const std::size_t per_rank = st.per_dir_cap * 10;
    const std::size_t slot_off =
        static_cast<std::size_t>(8 + st.per_toggle) * st.per_dir_cap;
    double* peer_dst =
        st.base + static_cast<std::size_t>(peer) * per_rank + slot_off;
    const double* my_src = st.base +
                           static_cast<std::size_t>(RankOf(
                               domain.RankLon(), domain.RankLat(), ntask_lon)) *
                               per_rank +
                           slot_off;
    double* dst = peer_dst;
    for (const NamedField& named : *fields) {
      CopyColumnRaw(*named.field, time_level, send0, j0, j1, nlev, dst);
      dst += per_column;
      CopyColumnRaw(*named.field, time_level, send1, j0, j1, nlev, dst);
      dst += per_column;
    }
    MPI_Win_sync(st.win);
    char sig = 0;
    MPI_Sendrecv(&sig, 0, MPI_BYTE, peer, 41, &sig, 0, MPI_BYTE, peer, 41,
                 ModelComm(), MPI_STATUS_IGNORE);
    MPI_Win_sync(st.win);
    const double* src = my_src;
    for (NamedField& named : *fields) {
      WriteColumnRaw(named.field, time_level, recv0, j0, j1, nlev, src);
      src += per_column;
      WriteColumnRaw(named.field, time_level, recv1, j0, j1, nlev, src);
      src += per_column;
    }
    return;
  }

  const int count = per_column * 2 * static_cast<int>(fields->size());
  static thread_local std::vector<double> send_buf, recv_buf;
  send_buf.resize(static_cast<size_t>(count));
  recv_buf.resize(static_cast<size_t>(count));
  int cursor = 0;
  for (const NamedField& named : *fields) {
    CopyColumn(*named.field, time_level, send0, j0, j1, nlev, &send_buf,
               &cursor);
    CopyColumn(*named.field, time_level, send1, j0, j1, nlev, &send_buf,
               &cursor);
  }
  MPI_Sendrecv(send_buf.data(), count, MPI_DOUBLE, peer, 41, recv_buf.data(),
               count, MPI_DOUBLE, peer, 41, ModelComm(), MPI_STATUS_IGNORE);
  cursor = 0;
  for (NamedField& named : *fields) {
    WriteColumn(named.field, time_level, recv0, j0, j1, nlev, recv_buf,
                &cursor);
    WriteColumn(named.field, time_level, recv1, j0, j1, nlev, recv_buf,
                &cursor);
  }
}

std::expected<void, std::string> ExchangeNamed(
    const Grid& grid, const Domain& domain, int ntask_lon, int ntask_lat,
    int time_level, std::vector<NamedField>* fields) {
  g_halo_probe.Restart();
  FillPole(grid, domain, ntask_lon, ntask_lat, time_level, fields);
  g_halo_probe.Mark(0);
  ExchangeLatitude(grid, domain, ntask_lon, ntask_lat, time_level, fields);
  g_halo_probe.Mark(1);
  ExchangeLongitude(grid, domain, ntask_lon, ntask_lat, time_level, fields);
  g_halo_probe.Mark(2);
  PeriodicLongitude(grid, domain, ntask_lon, ntask_lat, time_level, fields);
  g_halo_probe.Mark(3);
  g_halo_probe.Finish();
  return {};
}

}  // namespace

std::expected<void, std::string> FillHalos(const Grid& grid,
                                           const Domain& domain, int ntask_lon,
                                           int ntask_lat, State* state) {
  static thread_local std::vector<NamedField> fields;
  FieldsOfInto(state, &fields);
  return ExchangeNamed(grid, domain, ntask_lon, ntask_lat, state->itp, &fields);
}

std::expected<void, std::string> FillHalos(
    const Grid& grid, const Domain& domain, int ntask_lon, int ntask_lat,
    State* state, std::initializer_list<Field<4>*> only) {
  static thread_local std::vector<NamedField> all_fields, fields;
  FieldsOfInto(state, &all_fields);
  fields.clear();
  fields.reserve(only.size());
  for (const NamedField& named : all_fields) {
    for (Field<4>* want : only) {
      if (named.field == want) {
        fields.push_back(named);
      }
    }
  }
  if (fields.size() != only.size()) {
    return std::unexpected("FillHalos: 请求的场不在交换表里");
  }
  return ExchangeNamed(grid, domain, ntask_lon, ntask_lat, state->itp, &fields);
}

}  // namespace tiegcm
