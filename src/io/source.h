#ifndef TIEGCM_IO_SOURCE_H_
#define TIEGCM_IO_SOURCE_H_

#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "domain.h"
#include "input.h"
#include "model_time.h"
#include "state.h"
#include "surface.h"

namespace tiegcm {

// 源历史里的六个下边界面，对应 nchist.F:816-828 的 rdlbc 读进 fields.F:175-176
// 那组由 init_lbc 分配的 tlbc/ulbc/vlbc/tlbc_nm/ulbc_nm/vlbc_nm。它们不是可选的
// 装饰：dt 用 tlbc、duv 用 tlbc_nm 当最低层的界面温度，chapman 也用 tlbc 铺
// ti(1,:)。缺了它就是 0，而 chapman 的 rtrp=sqrt(rp·γ/ti) 于是变成 inf，再乘上
// 大天顶角渐近式给出的 0 直接得到 NaN——sco2/sco1/scn2 的最低层一炸，qrj 的
// qo2p/qn2p/qnp/qnop 跟着炸，elden 就把 NaN 写进 ne/nplus/o2p。
struct SourceBoundaries {
  Surface* tlbc = nullptr;
  Surface* ulbc = nullptr;
  Surface* vlbc = nullptr;
  Surface* tlbc_nm = nullptr;
  Surface* ulbc_nm = nullptr;
  Surface* vlbc_nm = nullptr;
};

// 下边界面的经度列映射：模型列 i（1..nlon+4，含周期列）对应文件里 0-based 的
// 第几列。源历史的 lon 维只有 nlon 列，装的是模型列 3..nlon+2——Fortran 的 rdlbc
// 用老 F77 接口 nf_get_vara_double，start 是 **1-based**，所以 start_3d(1)=
// lonbeg-2=1 就是 0-based 的第 0 列（nchist.F:912-927，写侧 wrfsech 同一条
// nchist.F:3726「write only 3:nlonp2 to exclude periodic points」）。模型列
// 1、2 与 nlon+3、nlon+4 是周期复制，回绕即得，这正是 rdsource.F:120-140 的
// mp_periodic_f2d 换进来的那几列。
//
// 单独成一个函数是因为这条映射抓不住：手上这份源历史的六个面全是常数
// （TLBC/TLBC_NM 恒 181 K，ULBC/VLBC 全 0），把 3 改成 2 或 4，逐点对拍照样
// 一位不差。它挡不住数据，就只能在映射本身上下钉子。
[[nodiscard]] int SourceBoundaryColumn(int model_lon, int nlon);

// 把源历史里 source_start 那一帧的 4 维预报量读进内部格点的 itp 层，并把六个
// 下边界面读进 boundaries。文件里没有的 4 维变量保持 0；六个面缺一个就报错，
// 因为它们的缺值不是"保持初值"而是上面那条 NaN 链。晕区不填。
//
// boundaries 的填法与 Fortran 等价但不需要 MPI：Fortran 是每个任务读自己那一段
// 经度、再用
// mp_periodic_f2d（rdsource.F:120-140）在两端任务之间换周期点；这六个
// 面整圈只有 nlon×nlat 个数，所以我们让每个任务都读整圈，再按
// gindex=(i-3) mod nlon 把包括周期列在内的每一列映射回同一圈。
//
// physics 不是摆设，它对应 Fortran 读取器的两处门控：
//   · rdf4d（nchist.F:1053-1070）在 dynamo<=0 时把 POTEN、在 calc_helium<=0
//     时把 HE 与 HE_NM **整块置 0 并且不读文件**；
//   · readsource（rdsource.F:178-183）随后看到 he 全数组还是 field_initval
//     （0，fields.F:24），就把 he 与 he_nm 钳成 pshelb=0.1154e-5（lbc.F:36）——
//     全数组，两个时间层、晕区也算。
// 氦的最终值由第二步决定，所以实现里只钳制、不假装抑制读取；POTEN 只有第一步。
// 少了第二步，降级位形的顶层就多出氦：cpktkm 里氦的系数最大（cp 的 5/4、kt 的
// 299），350 km 以上 cp/kt 偏到 1.4 倍，而 km 因为四个系数几乎相等看不出来。
//
// argon_glbm 是 `rdsource.F:165-172` 那第三条兜底需要的柱廓线（29 点表经
// `comp_ar.F:111-121` 插到本网格的界面高度）。Fortran 在**读完之后**检查
// `all(ar==field_initval)`：源历史没有 AR（或整块为 0）时用这条廓线填满 AR 与
// AR_NM。io 层不依赖 composition，所以由调用方算好传进来；空 span 表示不做这条
// 兜底——生产路径必须传，测试里只在确知源场带 AR 时才可省。同一处还复刻了
// N2D_NM←N2D（`rdsource.F:156-160`）与 HE←pshelb 的「全零才顶替」语义。
std::expected<void, std::string> ReadSource(
    const std::filesystem::path& path, ModelTime source_start,
    const PhysicsSpec& physics, const Grid& grid, const Domain& domain,
    State* state, const SourceBoundaries& boundaries,
    std::span<const double> argon_glbm = {});

}  // namespace tiegcm

#endif  // TIEGCM_IO_SOURCE_H_
