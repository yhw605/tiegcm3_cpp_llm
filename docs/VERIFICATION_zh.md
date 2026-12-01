# 验证报告：C++23 版 vs 原版 Fortran TIE-GCM 3.0

*English version: [VERIFICATION.md](VERIFICATION.md)*

本文汇总 `tiegcm_cpp`（`cpp/build-o3` 构建：GCC C++23，`-O3 -g -DNDEBUG -flto=auto -mavx2 -mno-fma -fno-math-errno`）在双路 Intel Xeon Gold 6226R Linux 主机上，与原版 NCAR TIE-GCM 3.0 Fortran 二进制（`tiegcm-oneapi:3.0` Docker 镜像）的多工况差异对拍与性能测试结果。

> **误差口径说明**：
> * `rms/peak` = 有效格点（$|x| < 10^{30}$，排除顶层哨兵 `1e36`）上的 $\mathrm{RMS}(\text{C++} - \text{Fortran}) / \max|\text{Fortran}|$。
> * `max/peak` = $\max|\text{C++} - \text{Fortran}| / \max|\text{Fortran}|$。

---

## 1. 自动化测试套件（`ctest --test-dir build-o3`）

| 测试集合 | 覆盖范围 | 结果 | 说明 |
| --- | --- | --- | --- |
| 核心单测与 `np=16` MPI 测试（`-LE "slow\|integration"`） | 数值算子、网格、I/O、晕区通信、电动力学、化学/成分、动力学、强迫 | **424 / 424 通过** | 8 项按条件跳过：6 项 `HistoryFixture.*`（缺外置 `tiegcm_1day.json` 历史产物）、`RemixHandshake`（无 HIDRA 对端）、`FieldBounds.DebugBuildAbortsOnOutOfRangeIndex`（`-DNDEBUG` 关闭断言） |
| Fortran 单步对拍门禁（`-L slow`） | `noE`、129 变量诊断、`nbyte=8` 逐位、`aurora`、`helium`、`tide`、`eddy_dif`、`bgrddata`、`see`、`dynamo`、`current_pg`、`orig` 非零电位、`np=16` | **13 / 13 通过** | 第 1 步次历史逐场对拍原版 Fortran 参考文件 |

---

## 2. 多工况单步对拍矩阵（`2.5° × 2.5° × 0.25`，`zitop=7`，`np=16`）

对照原版 Fortran 次历史输出（`verify_sech_*.nc`，float32）：

| 工况 | 物理与强迫条件 | 预报中性与离子场（`TN, UN, VN, O1, O2, NE, Z`）`max/peak` | `POTEN` `max/peak`（`maxdiff`） | 备注 |
| --- | --- | --- | --- | --- |
| `condB` | 高太阳活动（$F_{10.7}=200$，DOY 81，Heelis + Dynamo） | `0.00e+00`（`NE 1.07e-10`） | `7.92e-03`（`132.7 V`） | 预报场 float32 逐位一致 |
| `condC` | 北半球冬季跨年（DOY 356，$F_{10.7}=70$） | `0.00e+00`（`NE 5.36e-11`） | `4.93e-03`（`82.62 V`） | 预报场 float32 逐位一致 |
| `condD` | 地磁扰动（$K_p=6$，$B_z=-10\text{ nT}$） | `0.00e+00`（`NE 1.07e-10`） | `2.95e-03`（`221.1 V`） | 预报场 float32 逐位一致 |
| `condE` | 北向平静期（$K_p=1$，DOY 173，$B_z=+5\text{ nT}$） | `0.00e+00` | `4.46e-03`（`76.70 V`） | 预报场 float32 逐位一致 |
| `amie04` | 真实磁暴 AMIE（`NOV09_2004_{NH,SH}.NC`，2004 DOY 81） | `0.00e+00`（`NE 4.29e-10`） | `3.35e-03`（`242.2 V`） | `TIEPOT/TIEEKV/TIEEFX = 0.00e+00`；`FWIND` 内部层 `5.39e-15`（仅顶层 `k=nlevp1` 差 `3.06e-08`） |
| `amie2` | 合成双记录 AMIE | `0.00e+00`（`NE 2.14e-10`） | `2.20e-02`（`117.4 V`） | 合成测试峰值仅 5.3 kV；`TIEPOT = 0.00e+00` |
| `Weimer05` | `WEIMER05`（$B_x=0, B_y=-2, B_z=-5, V_{sw}=450, N_{sw}=8$，派生 `power`） | `TN 7.78e-08`、`NE 2.74e-07`、`UN 2.20e-06` | `3.65e-03`（`rms 1.24e-03`） | `ctpoten` 对齐至 10 位有效数字（`101.49717051 kV`） |

> **为什么第 1 步 `POTEN` 有 `~0.3%–0.8%` 差异**：C++ 版采用分布式 Schur 补直接分解 / 右预处理 GMRES 求解电位椭圆方程，而原版 Fortran 的 MUDPACK 多重网格在固定 V-cycle 后残差停滞在 `~1e-3` 量级。
>
> **关于 AMIE 下 `POTG/EKVG/EFXG`**：当 `AURORA=0` 时，Fortran 参考文件 `verify_sech_amie04.nc` 中这三个变量保留为 NetCDF 缺测填充值 `9.969e36`，而 C++ 版在 AMIE 激活时正常写出物理值。

---

## 3. 短窗口与 24 小时端到端对拍（`2.5° × 2.5° × 0.25`，`zitop=7`，`np=16`）

### 3.1 24 步基准（`bench24` 与 `Weimer05`）

| 算例 | C++ 耗时 | Fortran（`oneapi:3.0`）耗时 | `TN` `rms/peak` | `O1` `rms/peak` | `NE` `rms/peak` | `POTEN` `rms/peak`（`max/peak`） |
| --- | --- | --- | --- | --- | --- | --- |
| `bench24`（Heelis + Dynamo + Aurora + Helium + CurrentPG） | 主循环 `6.4 s`（3 次总墙钟 `12.28–12.45 s`，含约 5.9 s MPI/地磁初始化） | Step `8.10 s` + I/O `1.10 s`（总计 `10.83 s`，`0.34 s/步`） | `2.89e-05` | `5.09e-06` | `1.05e-04` | `9.45e-04`（`4.39e-03`） |
| `Weimer05`（24 步，Aurora + Helium + CurrentPG） | 主循环 `6.9 s`（总墙钟 `12.96 s`） | Docker 总墙钟 `54.20 s` | `1.42e-04` | `1.04e-05` | `2.54e-04` | `1.14e-03`（`2.63e-03`） |

### 3.2 6 小时与 24 小时全物理运行（`tiegcm_1day_dynamo24h`：2880 步，Heelis + Dynamo + Aurora + Helium + CurrentPG）

对照 Fortran `runs/oneday/prim_6h.nc` 与 `sech_3h.nc`：

* **24 小时（2880 步）总墙钟**：**`736.76 s`**（`loop 730.7 s`，不含初始化约 `0.254 s/步`，含初始化 `0.256 s/步`）。
* **6 小时（720 步）总墙钟**：**`189.15 s`**（约 `0.263 s/步`）。

| 积分时刻 | `TN` `rms/peak`（`max`） | `O1` `rms/peak` | `O2` `rms/peak` | `Z` `rms/peak` | `UN` `rms/peak` | `VN` `rms/peak` | `NE` `rms/peak` | `POTEN` `rms/peak`（`max`） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **6 h** | `1.16e-04`（`1.19e-03`） | `5.18e-05` | `2.41e-05` | `5.36e-05` | `9.12e-04` | `7.33e-04` | `7.78e-04` | `1.20e-03`（`5.05e-03`） |
| **12 h** | `1.20e-04`（`7.02e-04`） | `5.93e-05` | `3.50e-05` | `5.45e-05` | `8.78e-04` | `7.40e-04` | `1.27e-03` | `1.22e-03`（`5.05e-03`） |
| **18 h** | `1.39e-04`（`1.02e-03`） | `7.34e-05` | `4.41e-05` | `5.74e-05` | `9.19e-04` | `7.49e-04` | `1.57e-03` | `1.53e-03`（`6.35e-03`） |
| **24 h** | `1.48e-04`（`6.84e-04`） | `6.52e-05` | `4.45e-05` | `6.45e-05` | `9.38e-04` | `6.61e-04` | `1.03e-03` | `3.26e-03`（`8.78e-03`） |

### 3.3 24 小时 AMIE 2004 磁暴对拍（`amie04`，2880 步，`np=16`）

对照 Fortran `runs/oneday/prim_10d_amie04.nc` 第 1 帧（24 h）：

* **总墙钟**：**`733.43 s`**（`loop 725.0 s`）。
* **24 h 精度**（修复 `src/electrodynamics/dynamo_coefficients.cc` 中被 `colath.F` 覆盖的 `crit` 逻辑后）：
  * `TN`：`rms/peak = 3.472e-04`（`max 2.223e-03`）
  * `O1`：`2.386e-04`、`O2`：`1.480e-04`、`Z`：`1.352e-04`
  * `UN`：`1.126e-03`、`VN`：`1.043e-03`
  * `NE`：`1.357e-03`、`OP`：`1.363e-03`、`TE`：`2.542e-03`、`TI`：`1.354e-03`
  * `POTEN`：`1.608e-03`（`max 3.543e-03`）

*（修复前旧版在 24 h 时 `POTEN` 偏差高达 `7.26e-02`、`TN` 偏差 `1.51e-02`；修复后偏差缩小 40 余倍。）*

---

## 4. 其他分辨率与高顶网格（C++ 稳定性与耗时实测）

| 网格 | 算例 | 墙钟（`loop`） | 验证状态 |
| --- | --- | --- | --- |
| `5.0° × 5.0° × 0.5`（`29×36×72`，`zitop=7`） | `condB` 1 天（1440 步，`np=1`） | `190.14 s`（`186.9 s`） | 与 10-31 C++ 基线自对拍一致（`TN rms/peak = 2.443e-12`）；本机未编 5° Fortran 二进制 |
| `2.5° × 2.5° × 0.25`（`73×72×144`，`zitop=11` 高顶） | `mareqx_f70.nc` 24 步（`np=16`） | `15.22 s`（`8.8 s`） | C++ 稳定运行；本机未编 `zitop=11` Fortran 镜像 |
| `1.25° × 1.25° × 0.125`（`113×144×288`，`zitop=7`） | `condB` 3 步冒烟（`np=16`） | `58.37 s`（`16.7 s`） | C++ 稳定运行；本机未编 `1.25°` Fortran 镜像 |
| `0.625°` | — | 未运行 | 受限于机器内存上限明确跳过 |

---

## 5. 已知测试边界与未覆盖项

为保证结论客观透明，以下场景**尚未**在本版发布前完成端到端 24 小时 Fortran 对拍：
1. `Weimer01`、`SAPS`、`Eclipse`（日食）、`nudge`（四维/下边界松弛）及 `MAGE/GAMERA/HIDRA` 在线耦合仅有单测或单步验证，尚无 24 小时端到端 Fortran 对比数据。
2. `5°`、`2.5°/zitop=11` 与 `1.25°` 仅完成了 C++ 稳定性与自回归验证（宿主机仅编译了 `2.5°/zitop=7` 原版 Fortran 容器镜像）。
3. 多工况 10 天长积分（`condC/D/E`）的历史对拍（`TN rms/peak 1.09e-4 ~ 8.47e-4`）跑于 `2026-10-30`（早于后续向量化优化及本次 `amie_crit` 修复）；本次修复后已重跑完 24 小时 `amie04` 对拍，未重跑 10 天全长。
4. `Debug`（`-O0`）构建下的全量回归未在本次发布前重跑（全部验证均基于 `build-o3`）。
