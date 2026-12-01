# 衍生作品与修改声明（NOTICE）

本软件属于 NCAR TIE-GCM 的衍生作品。其使用受根目录 [`LICENSE`](LICENSE) 文件（对应上游 NCAR 发行版中的 `tiegcmlicense.txt`）所载《NCAR TIE-GCM 开源学术研究许可协议》约束。

## 上游来源

* **原始软件**：NCAR Thermosphere-Ionosphere-Electrodynamics General Circulation Model (TIE-GCM) 3.0
* **著作权人与许可方**：University Corporation for Atmospheric Research (UCAR) / National Center for Atmospheric Research (NCAR) / High Altitude Observatory (HAO)
* **原作者**：Raymond G. Roble 及相关贡献者（详见上游源文件头与 `CITATION.cff`）

## 主要修改与演进摘要（2026-10 至 2026-12）

1. **C++23 全量重构（`src/`、`tests/`、`CMakeLists.txt`）**：将 TIE-GCM 3.0 的核心动力学、中性/电离层化学与输运、外强迫、电动力学、MPI 共享内存晕区通信及 NetCDF 历史 I/O 重构为现代 C++23 实现（`tiegcm_cpp`）。
2. **算法与性能优化**：将原有 MUDPACK 迭代电位求解器替换为分布式 Schur 补块三对角直接求解 / 右预处理 GMRES 求解器；引入基于 `MPI_Win_allocate_shared` 的零拷贝共享内存晕区与环滤波，以及 AVX2 向量化超越函数内核。
3. **保留的 Fortran 胶水与测试参考后端（`fortran/`）**：
   * 生产二进制 `tiegcm_cpp` 仅保留链接两个轻量 Fortran 包装：`fortran/geopack_bind.F90`（`tiegcm_forcing`）与 `fortran/esmf_single.F90`（`tiegcm_coupling` 单 PET ESMF 初始化）；
   * `fortran/` 下的其余文件（`apex.F90`、`wei05sc_ref.F90`、`stencils_ref.F90`、`integrals_ref.F90`、`fft9.F` 等）仅服务于 GoogleTest 单元测试与差异对拍，不参与生产可执行文件链接。
4. **外置数据边界**：本仓库内置官方 IAGA IGRF-14 球谐系数文件（`data/igrf/igrf14coeffs.txt`）；上游大规模驱动/边界数据（`TIEGCM-Data`）及 Weimer/AMIE 系数文件未在本仓库再分发。

## LLM 接力重构说明

本 C++23 衍生代码库在人工监督、测试设计与原版 Fortran 差异对拍约束下，由**多个大语言模型（LLM）接力协作**完成架构拆解、代码迁移、缺陷定位修复与性能优化。
