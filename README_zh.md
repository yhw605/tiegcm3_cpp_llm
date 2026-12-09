# TIEGCM-CPP（NCAR TIE-GCM 3.0 非官方 C++23 重构版）

*English version: [README.md](README.md)*

> **重要声明 — 多 LLM 接力重构说明**
>
> 本仓库是 NCAR **TIE-GCM 3.0**（热层-电离层-电动力学通用环流模式）的**非官方、实验性 C++23 重构版本**。代码在人工监督、测试驱动与原版 Fortran 差异对拍的约束下，由**多个大语言模型（LLM）接力协作**完成架构拆解、翻译移植、缺陷排查与性能优化。
>
> **本软件属于 NCAR TIE-GCM 的衍生作品，其使用受根目录 [`LICENSE`](LICENSE) 文件所载《NCAR TIE-GCM 开源学术研究许可协议》约束。**

---

## 文档导航

* 中文：[`README_zh.md`](README_zh.md) · [`NOTICE_zh.md`](NOTICE_zh.md) · [`docs/USAGE_zh.md`](docs/USAGE_zh.md) · [`docs/VERIFICATION_zh.md`](docs/VERIFICATION_zh.md)
* English：[`README.md`](README.md) · [`NOTICE.md`](NOTICE.md) · [`docs/USAGE.md`](docs/USAGE.md) · [`docs/VERIFICATION.md`](docs/VERIFICATION.md)

---

## 开源协议与合规说明

本工程严格遵循原版 [`LICENSE`](LICENSE) 中的 **NCAR TIE-GCM Open Source Academic Research License Agreement**（衍生修改声明见 [`NOTICE_zh.md`](NOTICE_zh.md) / [`NOTICE.md`](NOTICE.md)）：

* **仅限科研、学术与非营利目的使用**；
* **禁止任何商业销售或收费许可/转让**（包括软件本身、衍生作品及由其生成的数据产品）；
* **禁止用于业务化用途**：不得用于生产面向大气状态功能性描述的业务化预报（forecast）、现报（nowcast）或后报（hindcast）产品；
* **Weimer 模型限制**：Weimer 高纬电位模型（含其 C++ 移植代码）不得脱离 TIE-GCM 单独提取、分发或另作他用；
* **学术引用**：请遵守 NSF CEDAR / NASA TIMED “Rules of the Road” 并按规范引用 NCAR TIE-GCM。

---

## 目录结构与可选 Fortran 对拍说明

* `src/`（`cloc` 统计约 4.11 万行 C++23/头文件，对应原版 `tiegcm/src` 约 4.47 万行 Fortran 代码）：包含主驱动、动力学、中性/离子化学输运、电动力学（Apex、IGRF-14、Heelis、Weimer、AMIE 及分布式 Schur 补 / GMRES 电位求解器）、外强迫、纯 C++ 球面双线性耦合、MPI 共享内存晕区交换与并行 NetCDF I/O。生产二进制 `tiegcm_cpp` 为纯 C++23 实现，零 Fortran 与零 ESMF 依赖。
* `fortran/`（默认关闭；仅在显式开启 `-DTIEGCM_ENABLE_FORTRAN_REF=ON` 时参与构建）：
  * **仅测试参考库**：`apex.F90`、`wei05sc_ref.F90`、`stencils_ref.F90`、`integrals_ref.F90`、`fft9.F` 等仅由 `tests/` 中的可选 Fortran 差异对拍单测链接。
* `data/igrf/igrf14coeffs.txt`：官方 IAGA IGRF-14 地磁球谐系数表。
* `tests/`（约 2.17 万行 C++/头文件）：GoogleTest 单元测试、`np=16` 并行一致性测试与可选的 Fortran 参考对拍测试。

---

## 与原版 Fortran（`tiegcm-oneapi:3.0`）对拍摘要

完整多工况测试矩阵、误差指标及未覆盖边界见 [`docs/VERIFICATION_zh.md`](docs/VERIFICATION_zh.md)。

* **自动化测试**（`build-o3`）：核心单测与 `np=16` MPI 测试 **424 / 424 通过**（8 项按外部数据/构建条件跳过），外加 **13 / 13** Fortran 单步门禁（`-L slow`）全部通过。
* **多工况单步对拍**（`2.5°/zitop=7`，`np=16`）：`condB`（高太阳活动 $F_{10.7}=200$）、`condC`（冬季 DOY 356）、`condD`（$K_p=6$ 扰动）、`condE`（$K_p=1$ 平静）、`amie04`（2004 年磁暴）与 `Weimer05` 第 1 步预报量（`TN, UN, VN, O1, O2, NE, Z`）与原版完全对齐至 float32 / `1e-8`–`1e-6` 级别，`POTEN` 差异 `2.9e-3`–`7.9e-3`（源于 C++ 精确 Schur/GMRES 求解器 vs 原版固定迭代 MUDPACK 残差）。
* **24 小时端到端全长对拍**（`2.5°/zitop=7`，`np=16`）：
  * **24 小时全物理**（2880 步，Heelis + Dynamo + Aurora + Helium + CurrentPG）：总墙钟 `736.76 s`（`loop 730.7 s`，约 `0.254 s/步`）；24 小时后 `TN rms/peak = 1.48e-04`、`O1 = 6.52e-05`、`O2 = 4.45e-05`、`Z = 6.45e-05`、`NE = 1.03e-03`、`POTEN = 3.26e-03`。
  * **24 小时 AMIE 2004 磁暴**（2880 步）：总墙钟 `733.43 s`（`loop 725.0 s`）；24 小时后 `TN = 3.47e-04`、`O1 = 2.39e-04`、`NE = 1.36e-03`、`POTEN = 1.61e-03`。
  * **`bench24`（24 步）**：C++ 主循环 `6.4 s`（含一次性初始化 3 次总墙钟 `12.28–12.45 s`），Fortran 原版 `8.10 s` step + `1.10 s` I/O（总计 `10.83 s`）。

---

## 快速构建与运行

完整依赖与 JSON 配置说明见 [`docs/USAGE_zh.md`](docs/USAGE_zh.md)。

```bash
conda activate cpp23
cmake -G Ninja -S . -B build-o3 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O3 -g -DNDEBUG"
cmake --build build-o3 -j8

export TIEGCM_DATA=/path/to/TIEGCM-Data
OMPI_MCA_osc=^ucx mpirun -np 16 --bind-to core ./build-o3/src/tiegcm_cpp <config.json>
```
