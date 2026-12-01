#include "primary.h"

#include <mpi.h>
#include <netcdf.h>

#include <vector>

#include "local_comm.h"

namespace tiegcm {
namespace {

bool UsesInterface(const std::string& name) {
  return name == "NE" || name == "OMEGA" || name == "Z" || name == "POTEN";
}

const Field<4>* FindField(const State& state, const std::string& name) {
  if (name == "TN") return &state.tn;
  if (name == "UN") return &state.un;
  if (name == "VN") return &state.vn;
  if (name == "O2") return &state.o2;
  if (name == "O1") return &state.o1;
  if (name == "HE") return &state.he;
  if (name == "OP") return &state.op;
  if (name == "N2D") return &state.n2d;
  if (name == "N4S") return &state.n4s;
  if (name == "NO") return &state.no;
  if (name == "AR") return &state.ar;
  if (name == "TI") return &state.ti;
  if (name == "TE") return &state.te;
  if (name == "NE") return &state.ne;
  if (name == "OMEGA") return &state.omega;
  if (name == "O2P") return &state.o2p;
  if (name == "Z") return &state.z;
  if (name == "POTEN") return &state.poten;
  if (name == "TN_NM") return &state.tn_nm;
  if (name == "UN_NM") return &state.un_nm;
  if (name == "VN_NM") return &state.vn_nm;
  if (name == "O2_NM") return &state.o2_nm;
  if (name == "O1_NM") return &state.o1_nm;
  if (name == "HE_NM") return &state.he_nm;
  if (name == "OP_NM") return &state.op_nm;
  if (name == "N2D_NM") return &state.n2d_nm;
  if (name == "N4S_NM") return &state.n4s_nm;
  if (name == "NO_NM") return &state.no_nm;
  if (name == "AR_NM") return &state.ar_nm;
  if (name == "MBAR") return &state.mbar;
  if (name == "BARM") return &state.barm;
  if (name == "XNMBAR") return &state.xnmbar;
  if (name == "XNMBARI") return &state.xnmbari;
  if (name == "SCHT") return &state.scht;
  if (name == "SCHTI") return &state.schti;
  if (name == "VC") return &state.vc;
  return nullptr;
}

std::vector<double> PackInterior(const Field<4>& field, int time_level,
                                 const Domain& domain, int nlev, int nlonp4) {
  const int lon0 = domain.ReadLon0();
  const int lon1 = domain.ReadLon1(nlonp4);
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const int nlon = lon1 - lon0 + 1;
  const int nlat = lat1 - lat0 + 1;
  std::vector<double> buffer(static_cast<size_t>(nlev) *
                             static_cast<size_t>(nlat * nlon));
  for (int k = 1; k <= nlev; ++k) {
    for (int j = lat0; j <= lat1; ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        const size_t index =
            (static_cast<size_t>(k - 1) * static_cast<size_t>(nlat) +
             static_cast<size_t>(j - lat0)) *
                static_cast<size_t>(nlon) +
            static_cast<size_t>(i - lon0);
        buffer[index] = field(k, i, j, time_level);
      }
    }
  }
  return buffer;
}

std::string PutSlab(int ncid, int var_id, const Domain& domain, int nlev,
                    int nlonp4, std::size_t record,
                    const std::vector<double>& buffer) {
  const int lon0 = domain.ReadLon0();
  const int lon1 = domain.ReadLon1(nlonp4);
  const int nlon = lon1 - lon0 + 1;
  const int nlat = domain.Lat1() - domain.Lat0() + 1;
  const size_t start[4] = {record, 0, static_cast<size_t>(domain.Lat0() - 1),
                           static_cast<size_t>(lon0 - 3)};
  const size_t count[4] = {1, static_cast<size_t>(nlev),
                           static_cast<size_t>(nlat),
                           static_cast<size_t>(nlon)};
  if (nc_put_vara_double(ncid, var_id, start, count, buffer.data()) !=
      NC_NOERR) {
    return "写入场失败";
  }
  return {};
}

}  // namespace

std::expected<void, std::string> WritePrimaryFrame(
    const std::filesystem::path& path, const Grid& grid, const Domain& domain,
    int ntask_lon, int ntask_lat, ModelTime when,
    const std::vector<std::string>& names, const State& state, int time_level,
    bool new_series, const HistoryNotes& notes, const LowerBoundaries* lower) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(ModelComm(), &rank);
  MPI_Comm_size(ModelComm(), &size);

  int ncid = -1;
  std::vector<int> var_ids(names.size(), -1);
  int lbc_ids[6] = {};
  std::size_t record = 0;
  std::string error;
  if (rank == 0) {
    int mtime_var = -1;
    if (new_series) {
      if (nc_create(path.c_str(), NC_CLOBBER | NC_NETCDF4, &ncid) != NC_NOERR) {
        error = "无法创建 " + path.string();
      } else {
        int time_id = 0;
        int lon_id = 0;
        int lat_id = 0;
        int lev_id = 0;
        int ilev_id = 0;
        int mtime_dim = 0;
        nc_def_dim(ncid, "time", NC_UNLIMITED, &time_id);
        nc_def_dim(ncid, "lon", static_cast<size_t>(grid.Nlon()), &lon_id);
        nc_def_dim(ncid, "lat", static_cast<size_t>(grid.Nlat()), &lat_id);
        nc_def_dim(ncid, "lev", static_cast<size_t>(grid.Nlevp1()), &lev_id);
        nc_def_dim(ncid, "ilev", static_cast<size_t>(grid.Nlevp1()), &ilev_id);
        nc_def_dim(ncid, "mtimedim", 4, &mtime_dim);
        int coord = 0;
        nc_def_var(ncid, "lon", NC_DOUBLE, 1, &lon_id, &coord);
        nc_def_var(ncid, "lat", NC_DOUBLE, 1, &lat_id, &coord);
        nc_def_var(ncid, "lev", NC_DOUBLE, 1, &lev_id, &coord);
        nc_def_var(ncid, "ilev", NC_DOUBLE, 1, &ilev_id, &coord);
        const int mtime_dims[2] = {time_id, mtime_dim};
        nc_def_var(ncid, "mtime", NC_INT, 2, mtime_dims, &coord);
        if (error.empty()) {
          error = DefineHistoryClock(ncid, time_id, notes);
        }
        for (size_t n = 0; n < names.size(); ++n) {
          const int vert = UsesInterface(names[n]) ? ilev_id : lev_id;
          const int dims[4] = {time_id, vert, lat_id, lon_id};
          if (nc_def_var(ncid, names[n].c_str(), NC_DOUBLE, 4, dims,
                         &var_ids[n]) != NC_NOERR) {
            error = "无法定义 " + names[n];
            break;
          }
        }
        if (error.empty()) {
          error =
              DefineFixedHistory(ncid, grid, "primary", notes, lower, lbc_ids);
        }
        if (error.empty() && nc_enddef(ncid) != NC_NOERR) {
          error = "无法结束 NetCDF 定义";
        }
        if (error.empty()) {
          std::vector<double> lon(static_cast<size_t>(grid.Nlon()));
          std::vector<double> lat(static_cast<size_t>(grid.Nlat()));
          std::vector<double> lev(static_cast<size_t>(grid.Nlevp1()));
          std::vector<double> ilev(static_cast<size_t>(grid.Nlevp1()));
          for (int i = 1; i <= grid.Nlon(); ++i) {
            lon[static_cast<size_t>(i - 1)] = grid.Glon(i);
          }
          for (int j = 1; j <= grid.Nlat(); ++j) {
            lat[static_cast<size_t>(j - 1)] = grid.Glat(j);
          }
          for (int k = 1; k <= grid.Nlevp1(); ++k) {
            lev[static_cast<size_t>(k - 1)] = grid.Zpmid(k);
            ilev[static_cast<size_t>(k - 1)] = grid.Zpint(k);
          }
          int lon_var = 0;
          int lat_var = 0;
          int lev_var = 0;
          int ilev_var = 0;
          nc_inq_varid(ncid, "lon", &lon_var);
          nc_inq_varid(ncid, "lat", &lat_var);
          nc_inq_varid(ncid, "lev", &lev_var);
          nc_inq_varid(ncid, "ilev", &ilev_var);
          nc_put_var_double(ncid, lon_var, lon.data());
          nc_put_var_double(ncid, lat_var, lat.data());
          nc_put_var_double(ncid, lev_var, lev.data());
          nc_put_var_double(ncid, ilev_var, ilev.data());
          if (error.empty()) {
            error =
                WriteFixedHistory(ncid, grid, domain, lower, lbc_ids, record);
          }
        }
      }
    } else {
      // Append: the file must already have been defined by a prior new_series
      // call. Frame index is queried from the file itself -- the writer holds
      // no cross-call counter, so appending to the same file from two distinct
      // series will fail immediately on missing variable names rather than
      // silently overwriting another series' frames.
      if (nc_open(path.c_str(), NC_WRITE, &ncid) != NC_NOERR) {
        error = "无法打开 " + path.string() + " 追加帧";
      } else {
        int time_id = 0;
        size_t frames = 0;
        if (nc_inq_dimid(ncid, "time", &time_id) != NC_NOERR ||
            nc_inq_dimlen(ncid, time_id, &frames) != NC_NOERR) {
          error = "历史文件里没有 time 维";
        } else {
          record = frames;
        }
        for (size_t n = 0; error.empty() && n < names.size(); ++n) {
          if (nc_inq_varid(ncid, names[n].c_str(), &var_ids[n]) != NC_NOERR) {
            error = "历史文件里没有变量 " + names[n];
          }
        }
        if (error.empty() && lower != nullptr) {
          error = LookupLowerBoundaries(ncid, lbc_ids);
        }
      }
    }
    if (error.empty() && nc_inq_varid(ncid, "mtime", &mtime_var) != NC_NOERR) {
      error = "历史文件里没有 mtime";
    }
    if (error.empty()) {
      const int mtime[4] = {when.day, when.hour, when.minute, when.second};
      const size_t mstart[2] = {record, 0};
      const size_t mcount[2] = {1, 4};
      if (nc_put_vara_int(ncid, mtime_var, mstart, mcount, mtime) != NC_NOERR) {
        error = "写出 mtime 失败";
      }
    }
    if (error.empty()) {
      error = WriteHistoryClock(ncid, record, when, notes);
    }
  }

  int ok = error.empty() ? 1 : 0;
  MPI_Bcast(&ok, 1, MPI_INT, 0, ModelComm());
  if (ok == 0) {
    if (rank == 0 && ncid >= 0) {
      nc_close(ncid);
    }
    if (rank != 0) {
      error = "0 号秩创建历史文件失败";
    }
    return std::unexpected(error);
  }

  const int nlev = grid.Nlevp1();
  for (size_t n = 0; n < names.size(); ++n) {
    const Field<4>* field = FindField(state, names[n]);
    if (field == nullptr) {
      error = "未知的场 " + names[n];
      break;
    }
    const auto slab =
        PackInterior(*field, time_level, domain, nlev, grid.Nlonp4());
    if (rank == 0) {
      const std::string put =
          PutSlab(ncid, var_ids[n], domain, nlev, grid.Nlonp4(), record, slab);
      if (!put.empty()) {
        error = names[n] + put;
      }
      for (int source = 1; source < size; ++source) {
        const int rank_lon = source % ntask_lon;
        const int rank_lat = source / ntask_lon;
        auto remote =
            Domain::Create(grid, ntask_lon, ntask_lat, rank_lon, rank_lat);
        const int nlon =
            remote->ReadLon1(grid.Nlonp4()) - remote->ReadLon0() + 1;
        const int nlat = remote->Lat1() - remote->Lat0() + 1;
        std::vector<double> incoming(static_cast<size_t>(nlev) *
                                     static_cast<size_t>(nlon * nlat));
        MPI_Recv(incoming.data(), static_cast<int>(incoming.size()), MPI_DOUBLE,
                 source, static_cast<int>(n), ModelComm(), MPI_STATUS_IGNORE);
        if (error.empty()) {
          const std::string put_remote = PutSlab(
              ncid, var_ids[n], *remote, nlev, grid.Nlonp4(), record, incoming);
          if (!put_remote.empty()) {
            error = names[n] + put_remote;
          }
        }
      }
    } else {
      MPI_Send(slab.data(), static_cast<int>(slab.size()), MPI_DOUBLE, 0,
               static_cast<int>(n), ModelComm());
    }
  }

  const std::string exchanged =
      // Primary history LBC is always double (Fortran def_lbc primary branch);
      // pass 8 to use the double pipeline.
      ExchangeLowerBoundaries(ncid, rank, size, ntask_lon, ntask_lat, grid,
                              domain, lower, lbc_ids, record, 8);
  if (error.empty()) {
    error = exchanged;
  }

  if (rank == 0 && ncid >= 0) {
    nc_close(ncid);
  }
  int failed = error.empty() ? 0 : 1;
  int any_failed = 0;
  MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, ModelComm());
  if (any_failed != 0) {
    if (error.empty()) {
      error = "其它秩写入失败";
    }
    return std::unexpected(error);
  }
  return {};
}

}  // namespace tiegcm
