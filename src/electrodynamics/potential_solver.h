#ifndef TIEGCM_ELECTRODYNAMICS_POTENTIAL_SOLVER_H_
#define TIEGCM_ELECTRODYNAMICS_POTENTIAL_SOLVER_H_

#include <expected>
#include <string>
#include <vector>

namespace tiegcm {

// pdynamo 电位方程（`pdynamo.F/solver` + mudpack `mudmod`）所解的 9 点线性系统。
//
// 求解域为北半球磁网格：经度 i=0..nmlon-1（周期，周期 = nmlon，Fortran 的
// i=1..nmlon，第 nmlon+1 列是 i=0 的周期副本），纬度 j=0..nmlat0-1（j=0 磁赤道，
// j=nmlat0-1 北极；Fortran nmlat0=(nmlat+1)/2）。
//
// 内点方程（Fortran `solver` 残差式，pdynamo.F:3886-3895）：
//     Σ_{slot} cofum(i,j,slot)·φ(neighbor_slot) = rhs(i,j)
// 9 个槽位（0-based）与邻居偏移：
//     0=E(i+1,j)   1=NE(i+1,j+1)  2=N(i,j+1)   3=NW(i-1,j+1)  4=W(i-1,j)
//     5=SW(i-1,j-1) 6=S(i,j-1)    7=SE(i+1,j-1) 8=center(i,j)
// 经度邻居按 nmlon 周期回绕；纬度邻居越界（如赤道行 j=0 的 j-1）不计入——
// 对应 Fortran 赤道行 slots 6/7/8(1-based) 恒为 0 的偶对称折叠。
// 北极行 j=nmlat0-1 为 Dirichlet：φ(i,pole)=pole_phi(i)（对应 mudpack nyd=1，
// `edges` 把该行化成单位行、`stenmd` 把右端化成 k·phihm_pole）。
struct PotentialSystem {
  int nmlon = 0;   // 周期经度未知量个数（Fortran nmlon）
  int nmlat0 = 0;  // 赤道→北极行数（Fortran nmlat0）
  // cofum：nmlon*nmlat0*9，行主序 [(j*nmlon+i)*9 + slot]（未修改模板，
  // 即 mudmod 调用之前的 cofum；极行内容会被 Dirichlet 覆盖，可任意）。
  std::vector<double> cofum;
  // rhs：nmlon*nmlat0，= c0(i,j,10)，行主序 [j*nmlon+i]（极行会被 pole_phi 覆盖）。
  std::vector<double> rhs;
  // pole_phi：nmlon，北极 Dirichlet 电位（= phihm(i,nmlat)，单位 V）。
  std::vector<double> pole_phi;

  double Cof(int i, int j, int slot) const {
    return cofum[(static_cast<std::size_t>(j) * nmlon + i) * 9 + slot];
  }
  double Rhs(int i, int j) const {
    return rhs[static_cast<std::size_t>(j) * nmlon + i];
  }
};

struct PotentialSolution {
  // phi：nmlon*nmlat0，行主序 [j*nmlon+i]，单位 V（j=0 赤道 → j=nmlat0-1 北极）。
  std::vector<double> phi;
  // phi_full：nmlon*nmlat，全纬对称镜像（nmlat=2*nmlat0-1），行主序 [jf*nmlon+i]。
  // 对应 rim_glb(i,48+j)=rim_glb(i,50-j)=φ(i,j)：jf=48+j0 为北半球、jf=48-j0 为
  // 南半球（jf=48 赤道共用，jf=0 南极、jf=nmlat-1 北极）。
  std::vector<double> phi_full;
};

// pdynamo 电位方程求解器。以 Eigen SparseLU 直接解 9 点系统，替代 mudpack
// 多重网格（mudpack isolve=2 收敛到同一未修改系统的解，仅容差 ~1%；直接解给出
// 精确解）。最终阶段此为纯 C++ 实现，不引入 mudpack Fortran 后端。
class PotentialSolver {
 public:
  [[nodiscard]] static std::expected<PotentialSolution, std::string> Solve(
      const PotentialSystem& sys);

  // 多进程（ModelComm）并行求解：用 P 路块三对角 Schur 补分解替代 Rank-0 独算
  // 整域带状 LU（保持 double 直接求解等价精度 ~1e-14，消除 15 核空闲等待）。
  // 进程数或纬度行数不足时自动退回 Rank-0 Solve + MPI_Bcast。
  [[nodiscard]] static std::expected<PotentialSolution, std::string>
  SolveParallel(const PotentialSystem& sys);
};

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_POTENTIAL_SOLVER_H_
