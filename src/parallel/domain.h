#ifndef TIEGCM_PARALLEL_DOMAIN_H_
#define TIEGCM_PARALLEL_DOMAIN_H_

#include <expected>
#include <string>
#include <utility>

#include "grid.h"

namespace tiegcm {

// Interior geographic-grid index bounds owned by one process, inclusive.
// Storage extends by 2 halo cells on every side.
class Domain {
 public:
  // rank_lon and rank_lat are 0-based. Longitude spans 1..nlon+4; latitude 1..nlat.
  static std::expected<Domain, std::string> Create(const Grid& grid,
                                                   int ntask_lon, int ntask_lat,
                                                   int rank_lon, int rank_lat);

  [[nodiscard]] int Lon0() const { return lon0_; }
  [[nodiscard]] int Lon1() const { return lon1_; }
  [[nodiscard]] int Lat0() const { return lat0_; }
  [[nodiscard]] int Lat1() const { return lat1_; }
  [[nodiscard]] int RankLon() const { return rank_lon_; }
  [[nodiscard]] int RankLat() const { return rank_lat_; }

  // Model longitude range read from files: skips periodic columns 1..2 on the
  // west and stops at nlon+2 on the east.
  [[nodiscard]] int ReadLon0() const;
  [[nodiscard]] int ReadLon1(int nlonp4) const;

 private:
  Domain(int lon0, int lon1, int lat0, int lat1, int rank_lon, int rank_lat);

  int lon0_ = 1;
  int lon1_ = 1;
  int lat0_ = 1;
  int lat1_ = 1;
  int rank_lon_ = 0;
  int rank_lat_ = 0;
};

// Matches mpi.F distribute_1d. my_rank is 0-based; returns inclusive bounds.
[[nodiscard]] std::pair<int, int> Distribute1d(int first, int last, int nprocs,
                                               int my_rank);

// Across the pole, model longitude i takes the value at the opposite longitude.
// nlonp4 is the length of 1..nlon+4.
[[nodiscard]] int OppositeLongitude(int i, int nlonp4);

// The polar halo at longitude i for this task needs data from another longitude
// task in the same latitude band. mpi.F mp_polelats_f3d uses three tables
// (needlons/lonswest/lonseast); here they are folded into a single lookup: the
// owner's buffer offset is lon - origin across count columns.
struct PolarSource {
  int rank_lon;  // Owning longitude task; global rank = rank_lat*ntask_lon + rank_lon
  int lon;       // Global index of the opposite longitude
  int origin;    // Owner task's lon0
  int count;     // Number of longitudes owned by that task
};

[[nodiscard]] PolarSource PolarSourceOf(int i, int nlonp4, int ntask_lon);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_DOMAIN_H_
