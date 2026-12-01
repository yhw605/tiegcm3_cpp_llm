#ifndef TIEGCM_PARALLEL_HALO_H_
#define TIEGCM_PARALLEL_HALO_H_

#include <expected>
#include <initializer_list>
#include <string>

#include "domain.h"
#include "state.h"

namespace tiegcm {

// 填充 itp 层的 ±2 晕区。内部格点不变。
// 顺序与 advance 里 pole、bndlats、bndlons 一致，最后补经度周期点。
std::expected<void, std::string> FillHalos(const Grid& grid,
                                           const Domain& domain, int ntask_lon,
                                           int ntask_lat, State* state);

// 同上，但只交换 `only` 里的那些场（必须都在 FieldsOf 那张表上）。
// 第二次晕区只刷新 AddDiagnostics 刚写过的场，其余场的晕区仍是上一次的。
std::expected<void, std::string> FillHalos(
    const Grid& grid, const Domain& domain, int ntask_lon, int ntask_lat,
    State* state, std::initializer_list<Field<4>*> only);

}  // namespace tiegcm

#endif  // TIEGCM_PARALLEL_HALO_H_
