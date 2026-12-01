# TIEGCM-CPP 使用与配置指南

*English version: [USAGE.md](USAGE.md)*

本文面向从独立 `cpp/` 仓库克隆源码的用户，说明编译、运行、测试与核心 JSON 配置规范。

---

## 1. 依赖与编译

### 工具链与依赖库

* C++23 编译器（已在 conda 环境 `cpp23` 的 GCC 下验证）
* Fortran 编译器（`gfortran`，用于生产链接的 `fortran/geopack_bind.F90`、`fortran/esmf_single.F90` 及测试对拍参考库）
* CMake >= 3.30、Ninja
* OpenMPI（需支持 MPI-IO）、并行 NetCDF-C
* ESMF（`esmf.mod` 与 `libesmf_fullylinked`）
* Eigen3、Intel MKL（LP64 sequential + OpenMPI）、FFTW3、JsonCpp、GoogleTest

> 注：`CMakeLists.txt` 在 `RelWithDebInfo` 下默认启用 `-mavx2 -mno-fma -fno-math-errno` 与 `-flto=auto`。若目标机器不支持 AVX2，请移除 `-mavx2`。

### 编译命令

```bash
conda activate cpp23

# 高性能发布构建（-O3，推荐用于模拟与基准测试）
cmake -G Ninja -S . -B build-o3 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O3 -g -DNDEBUG"
cmake --build build-o3 -j8

# 调试构建（-g -O0，启用调试越界检查）
cmake -G Ninja -S . -B build
cmake --build build -j8
```

---

## 2. 运行方式

```bash
export TIEGCM_DATA=/path/to/TIEGCM-Data   # 缺省回退 ~/data/TIEGCM-Data
OMPI_MCA_osc=^ucx mpirun -np 16 --bind-to core ./build-o3/src/tiegcm_cpp <config.json>
```

* **MPI 分解**：由 `mpi.ntask_lon * mpi.ntask_lat == np` 指定；省略 `mpi` 段时走单进程（`-np 1`）。
* **数据根目录**：配置中以 `data/...` 开头的相对路径会自动拼接到 `$TIEGCM_DATA` 下。
* **分段计时**：设置环境变量 `TIEGCM_PHASE_TIMING=1`，退出时各 rank 会打印分阶段平均耗时。

---

## 3. JSON 配置 Schema 概览（`tiegcm::Input::Load`）

`Input::Load`（定义在 `src/core/input.cc`）采用严格白名单校验：未知键、缺必填键、类型不符或互斥参数冲突都会在启动时直接报错退出。

### 顶层配置键

| 顶层键名 | 类型 | 必填 | 对应 Fortran Namelist | 说明 |
| --- | --- | --- | --- | --- |
| `label` | `string` | 是 | `LABEL` | 实验标识名（写入 NetCDF 全局属性） |
| `calendar` | `object` | 是 | `START_YEAR`, `START_DAY`, `CALENDAR_ADVANCE` | 起始年、年积日 DOY、日历推进开关（`1`/`0`） |
| `grid` | `object` | 是 | `DLAT`, `DLON`, `DLEV`, `ZIBOT`, `ZITOP` | 分辨率与对数气压边界（要求 `dlat_deg == dlon_deg`，`glon1_deg = -180.0`） |
| `time` | `object` | 是 | `STEP`, `NSTEP_SUB` | 主时间步长（秒）与 $O^+$ 输运子步数 |
| `source` | `object` | 是 | `SOURCE`, `SOURCE_START` | 启动场 NetCDF 文件路径与四元组起始时刻 `[day, h, m, s]` |
| `primary` | `object` | 是 | `OUTPUT`, `PRISTART`, `PRISTOP`, `PRIHIST`, `MXHIST_PRIM` | 主历史输出时间窗（支持单窗或时间窗数组） |
| `secondary` | `object` | 是 | `SECOUT`, `SECSTART`, `SECSTOP`, `SECHIST`, `SECFLDS`, `SECH_NBYTE` | 次历史诊断时间窗、精度（`4`/`8` 字节）与输出字段列表 |
| `boundary` | `object` | 是 | `GSWM_*`, `SABER_NCFILE`, `TIDI_NCFILE`, `CTMT_NCFILE`, `BGRDDATA_NCFILE` | 下边界潮汐与背景场文件（无下边界文件时可写 `{}`） |
| `forcing` | `object` | 是 | `POTENTIAL_MODEL`, `F107*`, `POWER*`, `CTPOTEN*`, `KP*`, `B*IMF*`, `SW*`, `GPI_NCFILE`, `IMF_NCFILE`, `SEE_NCFILE`, `AMIENH/S`, `JOULEFAC` | 高纬电位、太阳 EUV、地磁指数、太阳风 IMF 与 AMIE 强迫 |
| `physics` | `object` | 否 | `DYNAMO`, `AURORA`, `CALC_HELIUM`, `CURRENT_PG`, `CURRENT_KQ`, `SAPS`, `ECLIPSE`, `ENFORCE_N2` 等 | 物理过程开关（省略整段时走标准默认值） |
| `ionosphere` | `object` | 否 | `COLFAC`, `OPDIFF*`, `OPFLOOR`/`OPRATE`/`OPLEV`/`OPLATWIDTH`, `ET`, `ELECTRON_HEATING`, `TE_CAP`, `TI_CAP` | 电离层 $O^+$ 输运扩散与电子/离子温度调优 |
| `magnetic` | `object` | 否 | — | 可选 `igrf_coeffs` 路径（默认 `data/igrf/igrf14coeffs.txt`） |
| `mpi` | `object` | 否 | `NTASK_LAT`, `NTASK_LON` | 二维经纬 MPI 区域分解 |
| `nudge` | `object` | 否 | `NUDGE_*` | 下边界或四维全场松弛同化配置 |
| `tide`, `tide2`, `tide3m3` | `array` | 否 | `TIDE`, `TIDE2`, `TIDE3M3` | Hough 解析潮汐（`tide3m3` 与 Fortran 一致拒绝正值） |
| `eddy_dif` | `int` | 否 | `EDDY_DIF` | 涡扩散季节变化开关（`>0` 启用随 DOY 变化） |
| `duff` | `bool` | 否 | `DUFF` | $N(^2D)+O_2$ 反应速率温度依赖公式（Duff et al., 2003） |
| `hpss_path` | `string` | 否 | `HPSS_PATH` | 可选归档脚本输出路径 |

### 常用网格档位

| 档位 | `dlat_deg` / `dlon_deg` | `dlev` | `zibot`..`zitop` | `nres_grid` | 网格规模（层×纬×经） | 近似顶高 | 推荐 `step_seconds` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **5° 标准顶** | `5.0` | `0.5` | `-7..7` | `4` | `29 × 36 × 72` | ~500–600 km | `60`（`nstep_sub=10`） |
| **2.5° 标准顶** | `2.5` | `0.25` | `-7..7` | `5` | `57 × 72 × 144` | ~500–600 km | `30`（`nstep_sub=10`） |
| **2.5° 扩展高顶** | `2.5` | `0.25` | `-7..11` | `5` | `73 × 72 × 144` | ~800–1000 km | `30`（极强磁暴可用 `10–15`） |
| **1.25° 精细网格** | `1.25` | `0.125` | `-7..7` | `6` | `113 × 144 × 288` | ~500–600 km | `10–15`（`nstep_sub=10–20`） |

### 高纬电位模型（`forcing.potential_model`）

* `HEELIS`：Heelis 经验对流模型（`power`、`ctpoten`、`by_imf`，或由 `kp` / `gpi_ncfile` 派生）。
* `WEIMER` / `WEIMER05`：Weimer 2005 模型（`by_imf`、`bz_imf`、`swvel`、`swden`、`wei05sc`；可选 `bx_imf` / `imf_ncfile`；若省略 `power` 则与原版 Fortran 一样自动按 `Bz` 与太阳风速派生）。
* `WEIMER01`：Weimer 2001 模型（`weimer_ncfile`、IMF/AL 指数；不可同时指定 `ctpoten`）。
* `AMIE`：AMIE 同化高纬电动力学输入（`amienh`、`amiesh`；提供 AMIE 文件时会自动切换至 `AMIE`）。
* `NONE`：关闭外加高纬电位。

---

## 4. 测试

```bash
# 查看全部 CTest 用例
ctest --test-dir build-o3 -N

# 运行核心单测与 np=16 MPI 测试（跳过依赖外部 Fortran 参考历史的大体积用例）
OMPI_MCA_osc=^ucx ctest --test-dir build-o3 -LE "slow|integration" --output-on-failure

# 定点跑指定模块
OMPI_MCA_osc=^ucx ctest --test-dir build-o3 -R "Potential|Oplus|Weimer" --output-on-failure
```

依赖外置 `TIEGCM-Data` 数据或原版 Fortran 参考 NetCDF 历史文件的测试，在缺少对应文件时会自动触发 `GTEST_SKIP()`。
