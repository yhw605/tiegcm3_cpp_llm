#ifndef TIEGCM_PARALLEL_DOMAIN_H_
#define TIEGCM_PARALLEL_DOMAIN_H_

#include <expected>
#include <string>
#include <utility>

#include "grid.h"

namespace tiegcm {

// 一个进程拥有的地理网格内部下标，含端点。存储再向左右上下各扩 2。
class Domain {
 public:
  // rank_lon、rank_lat 从 0 计。经度范围是 1..nlon+4，纬度是 1..nlat。
  static std::expected<Domain, std::string> Create(const Grid& grid,
                                                   int ntask_lon, int ntask_lat,
                                                   int rank_lon, int rank_lat);

  [[nodiscard]] int Lon0() const { return lon0_; }
  [[nodiscard]] int Lon1() const { return lon1_; }
  [[nodiscard]] int Lat0() const { return lat0_; }
  [[nodiscard]] int Lat1() const { return lat1_; }
  [[nodiscard]] int RankLon() const { return rank_lon_; }
  [[nodiscard]] int RankLat() const { return rank_lat_; }

  // 从文件读入的模式经度。西端跳过周期点 1、2，东端停在 nlon+2。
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

// 与 mpi.F 的 distribute_1d 相同。my_rank 从 0 计，返回含端点的下标。
[[nodiscard]] std::pair<int, int> Distribute1d(int first, int last, int nprocs,
                                               int my_rank);

// 跨极点时，模式经度 i 取对面经度的值。nlonp4 为 1..nlon+4 的长度。
[[nodiscard]] int OppositeLongitude(int i, int nlonp4);

// 本任务在经度 i 上的极点晕区，要的是同一纬度带里另一个经度任务的数据。
// mpi.F 的 mp_polelats_f3d 用 needlons/lonswest/lonseast 三张表表达同一件事，
// 这里合成一次查询：owner 的缓冲区偏移是 lon - origin，共 count 列。
struct PolarSource {
  int rank_lon;  // 拥有该经度的经度任务，全局 rank = rank_lat*ntask_lon + 它
  int lon;       // 对面经度的全局下标
  int origin;    // 该任务的 lon0
  int count;     // 该任务拥有的经度个数
};

[[nodiscard]] PolarSource PolarSourceOf(int i, int nlonp4, int ntask_lon);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_DOMAIN_H_
