#include "domain.h"

#include <algorithm>

namespace tiegcm {

std::pair<int, int> Distribute1d(int first, int last, int nprocs, int my_rank) {
  const int length = last - first + 1;
  const int per_rank = length / nprocs;
  const int remainder = length % nprocs;
  const int start = first + my_rank * per_rank + std::min(my_rank, remainder);
  int end = start + per_rank - 1;
  if (remainder > my_rank) {
    end += 1;
  }
  return {start, end};
}

int OppositeLongitude(int i, int nlonp4) {
  const int half = nlonp4 / 2;
  if (i <= half) {
    return half + i - 2;
  }
  return 2 + i - half;
}

PolarSource PolarSourceOf(int i, int nlonp4, int ntask_lon) {
  const int source = OppositeLongitude(i, nlonp4);
  PolarSource best{0, source, 1, nlonp4};
  for (int rank = 0; rank < ntask_lon; ++rank) {
    const auto [first, last] = Distribute1d(1, nlonp4, ntask_lon, rank);
    if (source >= first && source <= last) {
      best.rank_lon = rank;
      best.origin = first;
      best.count = last - first + 1;
      break;
    }
  }
  return best;
}

Domain::Domain(int lon0, int lon1, int lat0, int lat1, int rank_lon,
               int rank_lat)
    : lon0_(lon0),
      lon1_(lon1),
      lat0_(lat0),
      lat1_(lat1),
      rank_lon_(rank_lon),
      rank_lat_(rank_lat) {}

int Domain::ReadLon0() const { return lon0_ == 1 ? 3 : lon0_; }

int Domain::ReadLon1(int nlonp4) const {
  return lon1_ == nlonp4 ? nlonp4 - 2 : lon1_;
}

std::expected<Domain, std::string> Domain::Create(const Grid& grid,
                                                  int ntask_lon, int ntask_lat,
                                                  int rank_lon, int rank_lat) {
  if (ntask_lon < 1 || ntask_lat < 1) {
    return std::unexpected("ntask_lon 与 ntask_lat 必须为正");
  }
  if (rank_lon < 0 || rank_lon >= ntask_lon || rank_lat < 0 ||
      rank_lat >= ntask_lat) {
    return std::unexpected("进程在经纬网格上的编号超出范围");
  }
  const auto [lon0, lon1] = Distribute1d(1, grid.Nlonp4(), ntask_lon, rank_lon);
  const auto [lat0, lat1] = Distribute1d(1, grid.Nlat(), ntask_lat, rank_lat);
  if (lon1 - lon0 + 1 < 4) {
    return std::unexpected("每个进程至少要有 4 个经度点");
  }
  return Domain(lon0, lon1, lat0, lat1, rank_lon, rank_lat);
}

}  // namespace tiegcm
