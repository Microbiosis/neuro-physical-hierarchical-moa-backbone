# 全仓 53/53 模块算术张量几何（ATG）审计、端口图分析与阻断级修复报告

- **基线提交**：`e159a04c29d2bdc92a5c32cdf0d6414ad6452868`
- **本轮改动**：已按根因修复全部可修缺陷（**A1–A8、A9 显式 `grid_shape` 与契约标注、A10–A13、A14 有效缺陷、A15 三路 DBI 镜像校验与偶维守卫、A16 补齐 `dream_gen.forward()` 并删除两处死核**，并修正 `distributed_sequence_parallel_adjoint.py` 文档 `O(D) → O(D+D²/G)`）。已纠误并确认 A14 中 4 项均系原物理/诊断约定（`lattice4d.flsg_links`、`ks_photon.free_massive_gap`、`ks_photon_mass` 负结果 2、`ks_omega` `x²` 模型选择）。
- **覆盖范围**：`hybrid_moa_vl_operator_suite/` 下全部 **53 个非 `__init__`/`__main__` 的 `.py` 文件**（52 个算子/内核模块 + 1 个五维隔离审计脚本，清理 A16 两死核后共 **166** 个 `@triton.jit` 定义）。
- **实测环境**：Windows PowerShell 5.1，PyTorch `2.14.1+cu132`，NVIDIA GeForce RTX 5070 Laptop GPU。
- **结构剥离补充（2026-12-23，全仓彻底剥离）**：已按“测试/审计不与算子本体混放”将 `hybrid_moa_vl_operator_suite/audit/` 迁至 `tests/audit/`，将 `spin_chirality/` 的 14 个格点/QFT 扩展验证模块、`__main__.py` 及 `operator.py` 内全部 P1–P45 审计逻辑迁至 `tests/physics_checks/spin_chirality/`，并将剩余 22 个单算子模块的内置验证/审计/基准/CLI 入口与 `payload/` 的 `report()` 及 7 个 CLI `--check` 入口全部迁至 `tests/physics_checks/`（`hybrid_moa_vl_operator_suite/` 现为 **38 个纯算子/内核模块 / 64 个 `.py` / 52,567 行 / 455 导出（无可选依赖 401）/ 166 `@triton.jit`**，零内置自检或 `__main__` 入口；最新隔离摘要 `[SOURCE SHA256] e6494420308e3c1b9b87a02e231568341f9f90c0db890a57716a7b32ef08f1c0`，`smoke_test.py` 16/16、五维审计 38/38、`--check-log` 38 项一致、`check_operator_coverage` 4/4、7/7 `payload --check`、`test_operator_audit` 8/8、`check_wpdu_completeness` 13/13、`inventory --minimal` 38/38 全部退出码 0）。
- **修复后全量验证**（剥离前 52 模块基线）：`pytest -p no:cacheprovider -q tests` **`214 passed, 244 subtests passed in 335.09s`**（退出码 `0`）；**8/8** `payload/* --check` 全部退出码 **`0`**；`spin_full` 基线 **45/45 通过（最大残差 `9.58e-07`）**。

---

## 一、ATG 判据与适用边界

依据 OpenAI 2026 年 12 月 11 日预印本《Arithmetic tensor geometry》（[openai/math 仓库 README](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md)）：

1. **加权线长下界（`thm:geometric-cost`）**：对平面上的共享指标张量 \(Y=\bigotimes_\nu D_{I_\nu}(d_\nu)\)，几何代价为 \(w(Y)=\sum_\nu \Delta(I_\nu)\log_2 d_\nu\)，其中 \(\Delta(I)\) 为点集凸包半周长（两点时即欧氏距离）。
2. **双误差切分秩下界（`thm:robust-cut-rank`）**：若 \(Y=Z+G+E\) 满足 \(Z\in 2^{-b}\mathbb{Z}\)、\(G\in 2^q\mathbb{Z}\)、\(\|E\|_F\le\epsilon\|Y\|_F\)（\(b\ge 0,\; q\ge 1,\; 0\le\epsilon<1\)），则任意二分切分展开秩满足：
   \[
   R \ge (1-\epsilon^2)\,r\,\frac{q-\log_2\!\bigl(1+\epsilon/\sqrt{1-\epsilon^2}\bigr)}{q+b}.
   \]
3. **高斯切分公式（`thm:code-cut`）**：有限阿贝尔群码张量的几何泛函等于各超平面切分对数秩的期望积分（引用 Forney–Trott 商群切分秩公式）。

**适用边界**：双线性共享指标张量、蝶形线性混合、跨模态双路矩阵、`ks_mps` 键维切分及线性图邻接/规范投影可直接套用上述切分秩与线长下界；非线性神经网络块则采用**局部雅可比切分秩（`r6`/`r9`/`r99`）、输入翻转传播、二阶混合差分、分块续算等价性与边界/精度对照**作工程化启发式审计，不把局部数值秩等同为高阶张量 ATG 代价。

---

## 二、硬件/通信端口图与切口容量分析

下面按实际代码中的**显存、寄存器、跨卡通信、状态缓冲与指标排布**绘制端口切分图，并把“端口物理宽度 / 代数秩上限”与“目标算子真实信息需求”并列对照。

### 2.1 三端双线性 + 蝶形混合（`moa_operators` × `compositional_synergy_operator`）

```mermaid
flowchart LR
    V["视觉端口 V (d=8)"] --> B["双线性共享核 D_{V,T,Y}(8)"]
    T["文本端口 T (d=8)"] --> B
    B -->|"目标要求 r_out >= 5.6605 (b=3,q=8,eps=0.1)"| CUT(("输出切口"))
    CUT --> M0["蝶形 mixed (equal: logit=0) -> 秩 1"]
    CUT --> M1["蝶形 mixed (biased: logit=ln 3) -> 秩 8"]
```

- 目标张量 `D_{1,2,3}(8)` 模态秩为 `[8, 8, 8]`，单位三角形半周长 `1.5`，理论线长 `1.5 × log₂(8) = 4.5 bit`。
- 代入 `thm:robust-cut-rank`（`r=8, b=3, q=8, ε=0.1`），双误差容忍下输出切口秩下界为 **`5.6605`**（至少需 6 维）。
- 受控串接仓库三阶蝶形混合器时，默认 `equal`（`logit=0`）把第三腿压缩到秩 **`1`**（相对误差 `0.9354`，直接击穿下界）；改用 `biased`（`logit=ln 3`）恢复至秩 **`8`**（但仍偏离 `2⁻³` 网格，相对误差 `0.6328`）。

### 2.2 跨卡环序列并行（`DistributedSequenceParallelModule`）

```mermaid
flowchart LR
    subgraph R0["Rank r (L_chunk tokens)"]
        X0["本地输入 x_chk [B, L_chunk, D]"]
    end
    subgraph R1["Rank r+1 (L_chunk tokens)"]
        X1["本地输入 x_chk [B, L_chunk, D]"]
    end
    X0 -->|"P2P 切口: q_cur[D/2] + p_cur[D/2] + W_cur[G,(D/G)^2]"| X1
    X1 -.->|"反向伴随: lam_q + lam_p + lam_W"| X0
```

- **端口真实宽度核对**：`LocalPhysicalBoundaryState`（及 `DistributedSequenceParallelModule.forward` 第 1687–1689 行）实际跨卡传递 `q_cur [B, D/2]`、`p_cur [B, D/2]` 与 `w_cur [B, G, D/G, D/G]`，单样本切口宽度为 **`D + D²/G`** 个标量——**并非模块文档第 33 行所称的 `O(D)`**。
- 当 `G=2`、`D=8` 时，端口宽 `8 + 32 = 40`；`[1,8,8]` 半序列过去维数 `32`，实测雅可比 `r6 = 31–32`、`r9 = 32`、`r99 = 10–12`（几乎占满半序列空间）。
- 当 `G=2`、`D=16` 时，端口宽 `16 + 128 = 144`；`[1,12,16]` 半序列过去维数 `96`，实测 `r6 = 95`、`r9 = 96`、`r99 = 21`。
- 若按此配置扩展到 `D=1024, G=2`，每样本单步边界通信将达 `1024 + 524,288 ≈ 525K` 浮点数（`fp32` 约 `2.0 MB/样本`、`fp64` 约 `4.0 MB/样本`）；增大分组数 `G` 可线性压缩 `W_bound` 端口宽度。

### 2.3 时滞皮层脊髓 ODE（`DelayedCorticospinalChaoticODEBlock`）

```mermaid
flowchart LR
    C0["Chunk 0 (past)"] -->|"旧方案: 仅终端 3*D (信息欠缺)"| OLD["续算失配 (R05)"]
    C0 -->|"现方案: 3 x [B, H=18, D] = 54*D 环缓冲"| C1["Chunk 1 (future, 误差 0.0)"]
```

- 因时滞核引用最近 `H=18` 步历史，切口真实信息需求超过单步终端向量 `3·D`。
- 实测 `[1,8,8]`（过去 32 维）下 `r6 = 26–27`、`r9 = 27`、`r99 = 6`；`[1,12,16]`（过去 96 维）下 `r6 = 80`、`r9 = 82`、`r99 = 14`（远大于 `3·16 = 48` 终端容量，必须保留 `54·D` 完整环缓冲才能实现 `0.0` 误差分块续算）。

### 2.4 混合注意力与 MoA 稀疏路由核（`MixtureOfAttentionOp` + `moa_triton_kernels`）

```mermaid
flowchart LR
    P["Proposals [B, N, L, D]"] -->|"Top-K gather (活跃读 = active*D)"| K["Triton 持久化聚合核"]
    K -->|"write-back"| O["Out [B, L, D]"]
    GO["dOut [B, L, D]"] -->|"atomic_add (A1 已修)"| DP["dProposals [B, N, L, D]"]
```

- `MixtureOfAttentionOp`（`sliding_window_size=3`）：因果滑窗 + sink 端口在 `[1,8,8]` 产生 `past r6 = 28, r99 = 14–15, future r6 = 0`；在 `[1,12,16]` 产生 `past r6 = 70, r99 = 31, future r6 = 0`（受滑窗截断影响低于 `96`）。
- `moa_triton_kernels` 反向端口：重复 Top-K 索引映射为**多写一**的扇入端口；修复前 `tl.store` 导致写冲突丢弃梯度（误差 `0.4330`），修复后改用 `acc_dtype` 下 `tl.atomic_add` 精确叠加（误差 `8.75e-18`）。
- 模拟器 HBM 计费端口：修复前仅按 `k_eff` 计算（同分平局下 `48 < 96` 低于真实活跃 I/O）；修复后统计同分展开后的 `active_proposal_reads` 与 `gamma/scale/sparse_w`（`216 ≥ 96`）。

### 2.5 块对角交错算子（`HybridInterleavedBlock`, `block_size=4`）

```mermaid
flowchart TB
    subgraph B0["Block 0: t=0,1,2,3"]
        U0["Woodbury Cayley 幺正混合 (块内双向)"]
    end
    subgraph B1["Block 1: t=4,5,6,7"]
        U1["Woodbury Cayley 幺正混合 (块内双向)"]
    end
    B0 -->|"cut=4: unitary 反向泄密 = 0.0"| B1
    KV["因果 Born-Sparse KV 分支 (任意 cut=1..7 反向泄密 = 0.0)"]
```

- 实测 `L=8, D=4, block_size=4`：`cut=1,2,3,5,6,7` 的 `unitary_branch` 反向泄密为 `0.268–0.624`（总输出 `0.236–0.549`），而跨块边界 `cut=4` 为 **`0.0`**；`kv_branch` 在全部切口均为 **`0.0`**。

### 2.6 `ks_mps` 站点排布线长对照（ATG 正向典范）

```mermaid
flowchart LR
    subgraph SEP["分离排布 [0,1,2,3,4,5,6,7]: 总线长 = 16.0 bit"]
        S0["0"] ---|"2"| S1["1"] ---|"4"| S2["2"] ---|"8"| S3["3"] ---|"16"| S4["4"] ---|"8"| S5["5"] ---|"4"| S6["6"] ---|"2"| S7["7"]
    end
    subgraph ADJ["相邻排布 [0,4,1,5,2,6,3,7]: 总线长 = 4.0 bit"]
        A0["0"] ---|"2"| A1["4"] ---|"1"| A2["1"] ---|"2"| A3["5"] ---|"1"| A4["2"] ---|"2"| A5["6"] ---|"1"| A6["3"] ---|"2"| A7["7"]
    end
```

- 分离排布中点切秩高达 `16`（截断至 `χ=8` 时相对误差 **`0.7071`**，`χ=16` 时 `0.0`）。
- 相邻排布将四对共享二值标签就近配对，中点切秩降为 **`1`**，总线长由 `16.0 bit` 降至 **`4.0 bit`（4× 压缩）**，`χ=1` 即可达 **`2.22e-16`** 机器精度。

### 2.7 端口容量与实测汇总表（含对称锁死自损案例）

| 算子 / 场景 | 实际切口 / 端口结构 | 端口容量或代数上限 | 需求 / 实测观测 | 结论 |
| --- | --- | --- | --- | --- |
| 三端双线性 + 蝶形 `d=8` | 三阶张量输出腿 | `equal` 秩 `1` / `biased` 秩 `8` | 需求 `≥ 5.6605`（`4.5 bit`） | 默认零初始化击穿下界 |
| `DistributedSequenceParallelModule` | Ring P2P `(q, p, W)` | `D + D²/G`（`40`/`144`） | `[1,8,8]` `r6=31–32`；`[1,12,16]` `r6=95` | **实际通信为 `O(D+D²/G)`（原文档误写 `O(D)`，已更正）** |
| `DelayedCorticospinalChaoticODEBlock` | 3 隔室环缓冲 | `54·D`（旧 `3·D`） | `[1,8,8]` `r6=26–27`；`[1,12,16]` `r6=80` | 旧端口容量不足导致续算失配（已修 R05） |
| `MixtureOfAttentionOp` | 滑窗+sink KV 缓冲 | `2·(S+W)·D` | `[1,8,8]` `r6=28`；`[1,12,16]` `r6=70` | 严格因果（`future r6 = 0`） |
| `HybridInterleavedBlock` (`B=4`) | 块对角幺正 + 因果 KV | 块内全连通 / 块间 0 | 块内反向 `0.236–0.624`；`cut=4` 为 `0.0` | 块内非因果属设计特性，须显式标注 |
| `ks_mps` 四标签双排布 | 一维 MPS 键维 `χ` | 分离 `16` / 相邻 `1`（中点） | 线长 `16.0 bit` → `4.0 bit` | 重排站点直接消除 4× 几何代价 |
| `b3_logits`（A7，**已修**） | 原只取 `streams[0]` → 现 3 通道分块 `B_3` | `1/6` → **`4/6`**（满 `B_3` 维数） | 奇异值 `[0.4485, 0.2789, 0.2069, 0.2058, 3.80e-16, 1.09e-16]` | 消除虚部单标量塌缩，实/虚对称 |
| 蝶形 / `SNNLNN`（A8，**已修**） | 默认 `butterfly_logits = ln(3)` | 支路秩 `1` → **满秩 `6/8/16/32`** | `ds_error = 1.11e-16` | 打破 `c=0.5` 对称锁死 |
| `WPDU` 读出初始化（A8，**已修**） | `linspace(0.5, -0.5, 3)` | 移出双随机列和零空间 | 首步梯度 `~3e-22` → **`0.093–0.435`** | 恢复 `m_static`/`m_dyn_proj` 首步梯度 |
| `CrossModalSemigroupLayer`（A8，**已修默认初值**） | `mix_logit` 默认 `ln(3)` | 秩 `8` → **秩 `16`** | 差模增益 `0.0 → 0.5`；`D` 离散步独立于 `dt`（`test_r09` 契约） | 已区分“离散混合”与“连续半群” |

---

## 三、阻断级修复前后实测对照（A1、A2、A3、A4、A5、A11）

| 编号 | 修复文件与改动要点 | 修复前实测（`HEAD e159a04`） | 修复后实测（当前工作树） |
| --- | --- | --- | --- |
| **A1** | [moa_triton_kernels.py](file:///d:/Github/neuro-physical-hierarchical-moa-backbone/hybrid_moa_vl_operator_suite/moa_triton_kernels/moa_triton_kernels.py)：`_persistent_moa_norm_sparse_topk_bwd_kernel` 写 `GradProposals_ptr` 改为 `tl.atomic_add`，`d_proposals` 以 `acc_dtype` 零初始化并在返回时转回 `p_c.dtype`；模拟器 `triton_bytes` 计入同分展开后的 `active_proposal_reads` 及权重/缩放参数。 | CUDA `duplicate` 梯度误差 **`0.4330`**；同分模拟器 `modeled_bytes = 48 < 96`。 | CUDA `unique` 误差 `6.56e-18`、**`duplicate` 误差 `8.75e-18`**；`fp64/fp32/fp16/bf16` 全过；模拟器 **`modeled_bytes = 216 ≥ 96`**（`three_slot_max_error = 0.0`）；`run_triton_kernel_verification()` 全过。 |
| **A2** | [llm_hierarchy_operators.py](file:///d:/Github/neuro-physical-hierarchical-moa-backbone/hybrid_moa_vl_operator_suite/llm_hierarchy_operators/llm_hierarchy_operators.py)：`generate()` 中 `valid` 布尔掩码仅用于空行校验与右填充左对齐，保留浮点加性偏置原始数值（右填充对齐空位填 `-inf`），解码步追加匹配 `dtype`/`device` 的 `0.0`。 | CPU/CUDA：`bias=−2.0` 失配 **`2/8`**；`bias=+3.0` 失配 **`6/8`**。 | CPU/CUDA：`bias=0.0, −2.0, +3.0, −inf` 全部失配 **`0/8`**；含右填充浮点加性偏置多步解码与手动左对齐逐词元完全一致。 |
| **A3** | [cpu_gpu_self_bootstrapping_operators.py](file:///d:/Github/neuro-physical-hierarchical-moa-backbone/hybrid_moa_vl_operator_suite/cpu_gpu_self_bootstrapping_operators/cpu_gpu_self_bootstrapping_operators.py)：`FusedImplicitFixedPointIFTFunction.forward` 在需梯度且 `not explicit_only` 时计算 exact 不动点残差（`fp64: 1e-9`, `fp32: 1e-5`, 低精 `1e-2`），未收敛时 `backward` 回退至同 `max_iters` 的 `implicit_fixedpoint_eager` 自动微分；推理（无梯度）零开销跳过校验。 | CUDA：`iters=1` 误差 **`0.06775`**（残差 `0.2480`）；`iters=2` 误差 **`0.00784`**（残差 `0.00654`）。 | CUDA：`1_ift` 最大中心差分误差 **`1.62e-10`**（`h=1e-4` 达 `2.11e-12`）；`2_ift` 最大误差 **`1.60e-10`**；`8_ift` 保持 IFT 路径（残差 `1.11e-16`，最大误差 `2.36e-10`）；`fp32` 与参考误差 `< 1e-4`。 |
| **A4** | [local_self_modifying_operators.py](file:///d:/Github/neuro-physical-hierarchical-moa-backbone/hybrid_moa_vl_operator_suite/local_self_modifying_operators/local_self_modifying_operators.py)：保留 `lambda_oja` 原始 `nn.Parameter` 以兼容 `state_dict` 与 `0.15` 默认行为，在 Triton 前/反向、eager 前/反向、NumPy 前/反向、`simulate_triton_local_self_mod_kernel` 与诊断 `mean_oja_homeostasis_scale` 中统一施加 `max(lambda_oja, 0.0)` 投影（负半轴 `d_lambda_oja = 0`）。 | CPU/CUDA：`lambda_oja = -1.0` 时输出与输入梯度均 **`False`（非有限）**。 | CPU/CUDA：`0.15, 0.0, -0.999, -1.0, -1.001` 全部有限；负值输出严格等价于 `0.0`，`d_lambda_oja == 0.0`，`mean_oja_homeostasis_scale == 1.0`；NumPy 与 tile 模拟器一致。 |
| **A5** | [nbsc_omega_operator.py](file:///d:/Github/neuro-physical-hierarchical-moa-backbone/hybrid_moa_vl_operator_suite/nbsc_omega_operator/nbsc_omega_operator.py)：入口补齐 `resource`、`plasticity`（`edge_shape`）、`activation`（`(B, segments, 2)`）、`angle`/`velocity`（`(B, segments)`）全部 5 个漏检字段形状校验，使 17/17 字段统一入口拦截。 | 批 `2` 传 `[:1]`：`resource/activation/angle/velocity` 跨样本梯度 **`0.978–1.000`**，`plasticity` 延迟报 `RuntimeError`。 | 5 字段传 `[:1]` 全部入口抛 **`ValueError`**（匹配 `"emission-payload layout"`）；配对批 `2` 跨样本梯度 **`0.0`**。 |
| **A11** | [viral_spatial.py](file:///d:/Github/neuro-physical-hierarchical-moa-backbone/hybrid_moa_vl_operator_suite/payload/viral_spatial.py)：保留模块常量 `HOSTS = 32` 兼容旧接口；新增 `_validate_adjacency`（非空方阵）与 `_validate_mode`（仅允许 `"share"`/`"broadcast"`）；`initial_world`、`step`、`critical_transmission`、`main` 均改由矩阵/载荷第一维推导宿主数并校验一致。 | `hosts=16` 直接抛 `ValueError: size 32 != 16`；`mode="bogus_mode"` / `"fanout"` **静默落入 `broadcast`**。 | `hosts=8, 12, 40` 全过；未知 `mode` 立即抛 `ValueError`；非方阵/空/1D 邻接与尺寸失配均抛 `ValueError`；`viral_spatial --check`、`--threshold --check`、`viral_channels --check` 全部退出码 `0`。 |

> 说明：A1 模拟器 `simulate_persistent_norm_sparse_topk_megakernel` 仍保留其类文档声明的“精确同分平局加权”语义（与 GPU 核传入全 3 槽位时误差 `0.0`），并修复了其 HBM 字节计费失真；若调用方使用硬 `torch.topk(k)` 截断同分分支，需知悉与平滑同分语义的差异。

---

## 四、全量缺陷清单（A1–A17）与当前状态

| 编号 | 级别 | 所属模块与位置 | 问题本质 | 当前状态与实测结果 |
| --- | --- | --- | --- | --- |
| **A1** | 高 | `moa_triton_kernels.py` | 稀疏路由反向 `tl.store` 写冲突；模拟器字节计费低于活跃 I/O；缺少硬 `topk` 同分口径 | **已修复**（`tl.atomic_add` + `acc_dtype`，`duplicate` 误差 `0.4330 → 8.75e-18`，`modeled_bytes` `48 → 216`，新增 `tie_mode="symmetric"\|"first"`） |
| **A2** | 高 | `llm_hierarchy_operators.py` | `generate()` 丢失浮点加性 `attention_mask` 偏置 | **已修复**（CPU/CUDA `bias=0/-2/+3/-inf` 失配 `2/8, 6/8 → 0/8`，右填充多步一致） |
| **A3** | 高 | `cpu_gpu_self_bootstrapping_operators.py` | CUDA 牛顿未收敛时仍无条件走 IFT 反向 | **已修复**（残差校验 + 未收敛回退同 `max_iters` 展开反向，`1_ift/2_ift` 误差 `0.06775/0.00784 → ≤1.62e-10`） |
| **A4** | 高 | `local_self_modifying_operators.py` | `lambda_oja=-1.0` 触发 `1 + lambda_oja*e_loc` 极点发散；配置允许负初值 | **已修复**（全路径 `max(lambda_oja, 0)` 投影 + 负半轴零梯度 + `LocalSelfModConfig.lambda_oja_init >= 0` 校验） |
| **A5** | 高 | `nbsc_omega_operator.py` | 5 个状态字段漏检批量形状（4 个静默串扰，1 个晚报错） | **已修复**（17/17 字段统一入口校验，传 `[:1]` 均抛 `ValueError`） |
| **A6** | 中高 | `riemannian_msa_diagnostics.py` | 欧氏投影丢舒尔补项，剪切合同变换 `0.0 → 0.29289` | **已修复**（改为 `im(G1+G2)` 联合核矩阵束广义特征值求解，`partial_shear` `0.29289 → 2.22e-16`） |
| **A7** | 高 | `compositional_synergy_operator.py` | `streams=[psi, psi.conj(), psi]` 只取 `[0]`，6 个 `b3_logits` 退化为 1/6 虚部标量 | **已修复**（NumPy/PyTorch 统一改为 3 通道分块 `B_3` 双随机混合，`b3_logits` 雅可比有效秩 `1/6 → 4/6`，达 `B_3` 凸多胞体固有维数 `(3-1)²=4`） |
| **A8** | 中 | `compositional_synergy`、`snn_lnn`、`cross_modal_semigroup`、`schrodinger_wpdu` | 全零蝶形秩 1；`WPDU` 均匀读出梯度 `~1e-22`；`mix_logit=0` 丢差模及离散 `D` 不满足半群复合律 | **已修复**（蝶形/液态默认秩 `2/1/1/1 → 6/8/16/32`；`WPDU` 首步梯度 `~3e-22 → 0.093–0.435`；`CrossModalSemigroupConfig` 新增 `mix_mode="discrete"\|"continuous"`，默认 `"discrete"` 保 `test_r09`，`"continuous"` 严格满足 `dt=0` 恒等误差 `0.0` 与 `D(0.25)D(0.5)=D(0.75)` 复合误差 `<1e-15`） |
| **A9** | 中 | `physical_wave_dynamics`、`high_order_pde_ode`、`adaptive_checkpointed_adjoint`、`hybrid_interleaved`、`compositional_synergy` | `_infer_2d_grid_shape` 因数跳变；块内非因果；`kraus` 单支路 `K_0 psi` | **已处理**（3 个 2D PDE 模块支持显式 `grid_shape=(Hs, Ws)`；`HybridInterleavedBlock` 显式暴露 `is_block_causal=True` / `is_intra_block_causal=False` 并说明下三角幺正必为对角阵；`CompositionalSynergyBlock._open_channel` 文档明确 `rho` 对全 `r_K` 求和而纯态返回收缩主支路 `K_0 ψ`） |
| **A10** | 中 | `payload/payload_core.py` | `shannon` 负值 `NaN`、`saturate` 除零、`bisect` 无校验、`random_graph` 孤立点 | **已修复**（补齐非负/正半饱和/括区间校验与连通分量最小桥边修复） |
| **A11** | 高 | `payload/viral_spatial.py`（及下游 `viral_channels.py`） | 硬编码 `HOSTS=32` 崩溃；未知 `mode` 静默落入 `broadcast` | **已修复**（可变 `hosts`、非空方阵校验、`mode` 白名单） |
| **A12** | 中 | `viral_operator`/`viral_host`/`viral_ecology`/`viral_lineage`/`viral_recombination`/`payload_survival` | 负 `dt`、非 bool `mutate`/负 `strength`、负 `composition`、短 `alleles` 返回 `NaN`、零/负 `chunk` 尺寸 | **已修复**（6 个模块入口校验全部补齐，8/8 `payload/* --check` 通过） |
| **A13** | 中 | `cross_modal_semigroup.py` | `adapt_discrete_event_to_info_state_np` 对 `[-0.5, 1.5]` 静默裁剪 | **已修复**（`np.clip` 前显式拒绝越界概率 `ValueError`） |
| **A14** | 中 | `fock`、`ks_mps`、`ks_photon_mass`、`ks_omega`、`ks_photon`、`lattice4d` | 泡利重复模式未拒、`xi_from_corr(0)` 伪拟合；接缝/`x²` 变号；`πN` 周期与 `link_unit_residual` | **有效缺陷已修 + 4 项纠误确认**：`fock.occupancy_state` 已拒越界与重复占据；`ks_mps.xi_from_corr` 已拒空窗/零信号。经核对源码：① `lattice4d.flsg_links` 实为严格 SU(2) 幺正（`U^H U - I = 2.24e-16`、`det - 1 = 2.22e-16`）；② `ks_photon.free_massive_gap` 的 `πN` 周期系磁通 `phi/N` 精确解析式（P37）；③ `ks_photon_mass.py` 第 88–91 行“负结果 2”主动证明 `Ê` 随接缝平移而变（非普适判据）；④ `ks_omega.py` 第 53–57/64–65 行主动用 `x²` 翻号（`-0.0329` vs `+0.0318`）作模型选择剔除 `x²`（散布 `5.3% → 1.67%`） |
| **A15** | 中 | `physical_wave_dynamics`、`high_order_pde_ode`、`adaptive_checkpointed_adjoint` | 3 处 DBI 重复实现；8 个旧 NumPy 包装覆写单槽缓存 | **已按隔离约束硬化**：遵循 `operator_independence_verification.py` 零兄弟依赖要求保留独立镜像；补齐 `DBIRelativisticVerletGaugeOp`/`AdaptiveDBIGaugeMembraneOp` 偶维 `d_model` 校验与镜像注释，并在 `test_atg_regressions.py` 新增三路前/反向 `0.0` 一致性回归与空缓存 `RuntimeError` 检查（并发请走 `forward_with_context`） |
| **A16** | 低 | `sleep_subconscious_neuro`、`llm_hierarchy_operators`、`spin_chirality/operator` | `dream_gen` 无 `forward()`；2 个未调用死核（`_flash_bwd_kernel`、`_seq_fwd_kernel`） | **已修复**（已补齐 `dream_gen.forward()`；已确认 `_flash_bwd_kernel` 与 `_seq_fwd_kernel` 分别被零原子确定性 `_flash_bwd_dkdv_kernel`/`_flash_bwd_dq_kernel` 及宽加载 `_seq_fwd_wide`/`_seq_fwd_wide_tv` 取代且全仓零引用，现已删除，`@triton.jit` 定义 `168 → 166`） |
| **A17** | 低 | `ks_dispersion.py` L799–800 | `Z_loc/Z(x=1)=nan` 系 `Z ≤ 1e-12` 刻意保护，防除零误导 | 非缺陷（保留） |

> 另注：同步修正了 `distributed_sequence_parallel_adjoint.py` 第 33 行文档描述——将边界传输体积从错误的 `O(D)` 更正为与 `LocalPhysicalBoundaryState` 实际结构一致的 **`O(D + D²/G)`**（`q_bound[D/2] + p_bound[D/2] + W_bound[G, (D/G)²]`）。

---

## 五、53/53 全量逐模块 ATG 审计矩阵（全量修复后状态）

> 图例：`✓` 实测通过无异常（**42**）；`⚠` 含设计边界/零兄弟隔离约束/审计盲区提示（**11**：`#07, #09, #10, #12, #15, #19, #20, #24, #25, #26, #53`）；`✗` 可复现错误或崩溃（**0**）。合计 `42 + 11 + 0 = 53`。

### 5.1 领域模块 A1/A2/D（12 个）

| # | 模块路径 | 切分行为（新块 `past / future r6`） | 关键实测 / 修复状态 | 状态 |
| --- | --- | --- | --- | --- |
| 01 | `baryogenesis_parity_operators/baryogenesis_parity_operators.py` | 单向（`12–24 / 0`） | `8+8` vs `16`（7 元组）误差 `0.0`；`fp16/bf16/L17/隔离` 全过 | ✓ |
| 02 | `corticospinal_chaotic_operators/corticospinal_chaotic_operators.py` | 单向（`26–80 / 0`） | `8+8` vs `16`（3×`[1,18,16]`）误差 `0.0`；全过 | ✓ |
| 03 | `cpu_gpu_self_bootstrapping_operators/cpu_gpu_self_bootstrapping_operators.py` | 旧双向（`16–40 / 16–41`），新单向（`8–16 / 0`） | **A3 已修**：未收敛回退展开反向，CUDA `1/2/8_ift` 误差 `≤2.36e-10` | ✓ |
| 04 | `dissociative_trauma_neuro_operators/dissociative_trauma_neuro_operators.py` | 单向（`27–56 / 0`） | 无 `state` 续算；`fp16/bf16/L17/隔离` 全过 | ✓ |
| 05 | `neuro_nonlinear_operators/neuro_nonlinear_operators.py` | 单向（`28–78 / 0`） | 无 `state` 续算；`fp16/bf16/L17/隔离` 全过 | ✓ |
| 06 | `quantum_resource_phasing_operators/quantum_resource_phasing_operators.py` | 单向（`12–24 / 0`） | 无 `state` 续算；`fp16/bf16/L17/隔离` 全过 | ✓ |
| 07 | `quantum_tidal_operators/quantum_tidal_operators.py` | 旧单向，**新双向（`28–90 / 28–90`）** | FFT 周期边界非因果；其余全过 | ⚠ |
| 08 | `sleep_subconscious_neuro_operators/sleep_subconscious_neuro_operators.py` | 旧双向，新逐向量（`0 / 0`） | **A16 已修**：`dream_gen.forward()` 已补齐；`sleep_consolidate()` 正常 | ✓ |
| 09 | `spinal_cord_pathway_operators/spinal_cord_pathway_operators.py` | 单向（`20–40 / 0`） | 解析核位置依赖（置换误差 `0.404–0.498`）；其余全过 | ⚠ |
| 10 | `supermembrane_spacetime_operators/supermembrane_spacetime_operators.py` | 旧单向，**新双向（`24–56 / 24–56`）** | 非因果边界提醒；其余全过 | ⚠ |
| 11 | `tulpa_neuro_operators/tulpa_neuro_operators.py` | 单向（`16–32 / 0`） | 无 `state` 续算；`fp16/bf16/L17/隔离` 全过 | ✓ |
| 12 | `vacuum_zpe_fluctuation_operators/vacuum_zpe_fluctuation_operators.py` | 旧双向，新单向（`20–40 / 0`） | 旧类非因果提醒；新块全过 | ⚠ |

### 5.2 核心 B/C/E、Triton 内核与 LLM（5 个）

| # | 模块路径 | 切分 / 关键指标 | 缺陷 / 修复状态 | 状态 |
| --- | --- | --- | --- | --- |
| 13 | `nbsc_omega_operator/nbsc_omega_operator.py` | 17 状态字段闭环递推 | **A5 已修**：17/17 字段统一入口校验，传 `[:1]` 均抛 `ValueError` | ✓ |
| 14 | `local_self_modifying_operators/local_self_modifying_operators.py` | 单向（`16–64 / 0`）；Delta-Oja `8+8` `≤4.44e-16` | **A4 已修**：全路径非负投影消除 `-1.0` 极点 | ✓ |
| 15 | `moa_operators/moa_operators.py` | 单向（`28–70 / 0`）；步进 vs 整段 `1.11e-16` | VL 非因果融合无掩码（右填充泄密 `0.0416`） | ⚠ |
| 16 | `moa_triton_kernels/moa_triton_kernels.py` | 双线性核 vs 模拟器 `8.88e-16` | **A1 已修**：`tl.atomic_add` 重复梯度误差 `8.75e-18`；模拟器计费 `216 ≥ 96` | ✓ |
| 17 | `llm_hierarchy_operators/llm_hierarchy_operators.py` | 单向（`28–90 / 0`） | **A2/A16 已修**：浮点加性偏置失配 `0/8`；已删死核 `_flash_bwd_kernel` | ✓ |

### 5.3 薛定谔波粒对偶族（6 个）

| # | 模块路径 | 切分 / 对偶 / 几何指标 | 缺陷 / 边界 | 状态 |
| --- | --- | --- | --- | --- |
| 18 | `schrodinger_wpdu_operators/schrodinger_wpdu_operators.py` | 幺正漂移 `4.44e-15`；Sinkhorn 残差 `1.00e-6` | **A8 已修**：非均匀读出初始化，首步梯度 `~3e-22 → 0.093–0.435` | ✓ |
| 19 | `schrodinger_wpdu_operators/hybrid_interleaved_operator.py` | `real_imag` 误差 `0.0`；`kv` 反向 `0.0` | `unitary_branch` 块内反向泄密 `0.236–0.624`，`cut=4` 为 `0.0`（既定块内契约） | ⚠ |
| 20 | `schrodinger_wpdu_operators/compositional_synergy_operator.py` | 4 模式迹均为 `1.0`；`ds_error=1.11e-16` | **A7/A8 已修**（`b3_logits` 秩 `4/6`，蝶形默认满秩）；`kraus` 单支路 `K_0 psi` 契约保留（A9） | ⚠ |
| 21 | `schrodinger_wpdu_operators/snn_lnn_hybrid_operator.py` | 静默输出 `0.0`、梯度有限 | **A8 已修**：液态蝶形支路默认满秩（`d=6/8/16/32`） | ✓ |
| 22 | `schrodinger_wpdu_operators/riemannian_msa_diagnostics.py` | 拉回秩 `2`；Fisher-Rao 精确 | **A6 已修**：联合核矩阵束广义特征值，`partial_shear` `0.29289 → 2.22e-16` | ✓ |
| 23 | `schrodinger_wpdu_operators/cross_modal_semigroup.py` | 全精度有限；负 `gamma`/NaN `dt`/广播形状全拒 | **A8/A13 已修**：默认 `mix_logit=ln(3)`，越界概率抛 `ValueError` | ✓ |

### 5.4 基础设施模块（5 个）

| # | 模块路径 | 切分 / 一致性指标 | 缺陷 / 边界 | 状态 |
| --- | --- | --- | --- | --- |
| 24 | `physical_wave_dynamics_operators/physical_wave_dynamics_operators.py` | 逐点 `0/0`、辛单向 `8–16/0`、2D 场双向 `32–64` | `kappa_shut_raw` 梯度 `None`；`_infer_2d_grid_shape`（A9）；DBI 重复/旧缓存（A15） | ⚠ |
| 25 | `high_order_pde_ode_megakernels/high_order_pde_ode_megakernels.py` | 同上 | `_infer_2d_grid_shape`（A9）；DBI 重复 `0.0` / 旧缓存（A15） | ⚠ |
| 26 | `adaptive_checkpointed_adjoint_megakernels/adaptive_checkpointed_adjoint_megakernels.py` | `seg_len=1..8` vs `16`：`dx_diff ≤ 8.88e-16` | DBI 与 #24/#25 完全重复（A15） | ⚠ |
| 27 | `distributed_sequence_parallel_adjoint/distributed_sequence_parallel_adjoint.py` | 单向 `31–95 / 0`；`num_ranks=2,4` 误差 `0.0` | 单机/Gloo 已测；边界通信实为 `D + D²/G` | ✓ |
| 28 | `deepspeed_megatron_physics_plugin/deepspeed_megatron_physics_plugin.py` | `HybridPhysicalMoABlock` 单向 `8–16/0`；14 参数全有梯度 | `dist2` Gloo 退出码 `0`（未测多机 NCCL） | ✓ |

### 5.5 载荷算子族 `payload/`（9 个）

| # | 模块路径 | 切分 / 图谱 / 边界指标 | 缺陷 / 修复状态 | 状态 |
| --- | --- | --- | --- | --- |
| 29 | `payload/payload_core.py` | 7 图切秩与非对称性已核验 | **A10 已修**：`saturate/shannon/bisect` 校验与 `random_graph` 连通修复 | ✓ |
| 30 | `payload/viral_operator.py` | 雅可比满秩 `13/13` | **A12 已修**：拒负/非有限 `dt`、负 `steps` 与非法 `state` 形状 | ✓ |
| 31 | `payload/viral_host_operator.py` | `--check` 9/9 通过（退出码 `0`） | **A12 已修**（复用 `ViralHostOperator` 入口校验） | ✓ |
| 32 | `payload/viral_ecology.py` | `--check` 5/5 通过（退出码 `0`） | **A12 已修**：拒负 `dt` 与负/非有限 `composition` | ✓ |
| 33 | `payload/viral_lineage.py` | `--check` 6/6 通过（退出码 `0`） | **A12 已修**：拒负 `dt`、非 bool `mutate` 与负 `strength` | ✓ |
| 34 | `payload/viral_recombination.py` | `--check` 3/3 通过（退出码 `0`） | **A12 已修**：`traits()` 拒长度 `< LOCI` 数组 | ✓ |
| 35 | `payload/viral_spatial.py` | `--check` 与 `--threshold --check` 退出码 `0` | **A11 已修**：可变 `hosts`、方阵校验、`mode` 白名单 | ✓ |
| 36 | `payload/viral_channels.py` | `--check` 4/4 通过（退出码 `0`） | **A11 已修**（复用 `viral_spatial.simulate`） | ✓ |
| 37 | `payload/payload_survival.py` | `--check` 4/4 通过（退出码 `0`） | **A12 已修**：`chunk()` 拒非正整数 `size/stride` | ✓ |

### 5.6 自旋手性与格点规范族 `spin_chirality/`（15 个，P1–P45 全过）

| # | 模块路径 | ATG 切分 / 物理指标 | 缺陷 / 边界 | 状态 |
| --- | --- | --- | --- | --- |
| 38 | `spin_chirality/operator.py` | `su2_exp ≤1.11e-16`；严格因果；拒负 `dt` | **A16 已修**：已删死核 `_seq_fwd_kernel` | ✓ |
| 39 | `spin_chirality/fock.py` | 正则反对易 `0.0`；乘积/纠缠切秩 `1/2` | **A14 已修**：`occupancy_state` 拒越界与重复占据（遵守泡利排斥） | ✓ |
| 40 | `spin_chirality/kogut_susskind.py` | 弦张力误差 `3.33e-16`；`g=0` 势能 `0.0` | 无 | ✓ |
| 41 | `spin_chirality/ks_ed.py` | 高斯定律压缩 `256 → 70`；纠缠熵 `0.7731 bit` | 无 | ✓ |
| 42 | `spin_chirality/ks_basis.py` | `257` 态；平移幺正误差 `0.0` | 无 | ✓ |
| 43 | `spin_chirality/ks_lanczos.py` | 矩阵自由能隙 vs ED 误差 `6.77e-15` | 无 | ✓ |
| 44 | `spin_chirality/ks_mps.py` | MPO 键维 `8`；相邻 `4.0 bit` vs 分离 `16.0 bit` | **A14 已修**：`xi_from_corr` 拒空窗/非有限/全零信号 | ✓ |
| 45 | `spin_chirality/ks_photon.py` | P37 通过（`3.16e-7`） | **纠误**：`πN` 周期系磁通 `phi/N` 精确解析式 | ✓ |
| 46 | `spin_chirality/ks_photon_weight.py` | P38 通过（`3.32e-7`） | 无（约定键 `'j'`） | ✓ |
| 47 | `spin_chirality/ks_photon_mass.py` | P39 通过（`2.01e-7`） | **已确认**：接缝敏感性系模块“负结果 2”（L88–91）刻意量化 | ✓ |
| 48 | `spin_chirality/ks_dispersion.py` | P40 通过（`1.92e-7`） | `Z_loc/Z(x=1)=nan` 为刻意防误导保护（A17） | ✓ |
| 49 | `spin_chirality/ks_omega.py` | P42 通过（`4.96e-13`） | **已确认**：`x²` 翻号系模型选择剔除依据（L53–57/L64–65） | ✓ |
| 50 | `spin_chirality/lattice1d.py` | 切秩 `4→2→1`；禁闭/极点拒算正常 | 无 | ✓ |
| 51 | `spin_chirality/lattice4d.py` | `gamma5_herm_residual=0.0`；P17 精确 | **纠误**：`flsg_links` 严格 SU(2) 幺正（`U^H U - I = 2.24e-16`，`det - 1 = 2.22e-16`） | ✓ |
| 52 | `spin_chirality/schwinger.py` | `Π(0)=1/π`；拒阈上 `q²=4m²` | 无 | ✓ |

### 5.7 审计脚本自身（1 个）

| # | 模块路径 | 核对结果 | 盲区 | 状态 |
| --- | --- | --- | --- | --- |
| 53 | `audit/operator_independence_verification.py` | 清单与实际 **52/52 零漏零多**；`166` 个 `@triton.jit` | 后四维仅测逐位置解析核，无法检验跨位置信息传递 | ⚠ |

---

## 六、回归套件与验证结果

`tests/atg_audit/` 已整理为可复现目录（详见 [tests/atg_audit/README.md](../tests/atg_audit/README.md)）：
- 诊断探针：`labels.py`、`interfaces.py`、`cuts.py`
- 自动化回归：`test_atg_regressions.py`

### 6.1 实测命令与结果

- `pytest -p no:cacheprovider -q tests`：**`214 passed, 244 subtests passed in 335.09s`**（退出码 `0`，较基线 `156 passed` 新增 **58** 项 ATG 回归测试，含全部 A1–A14、A16 回归及双进程 Gloo `test_dist_2proc.py`）。
- 全部 **8/8** `payload/* --check` 自检（`viral_host_operator` 9/9、`viral_ecology` 5/5、`viral_lineage` 6/6、`viral_recombination` 3/3、`viral_spatial` 3/3、`viral_spatial --threshold` 3/3、`viral_channels` 4/4、`payload_survival` 4/4）：全部退出码 **`0`**。
- `fock.check_canonical(4)`、`fock.check_pauli(4)`（残差 `0.0`）及有效 `ks_mps.xi_from_corr`：退出码 **`0`**。
- `moa_triton_kernels.run_triton_kernel_verification()`：通过（`fp64` 误差 `≤2.66e-15`，`fp32` 误差 `≤1.91e-06`）。
- `python -B -m hybrid_moa_vl_operator_suite.audit.operator_independence_verification` → 已生成并随 A8/A9/A15 收口刷新 [operator_independence_2026-12-23.log](operator_independence_2026-12-23.log)（退出码 **`0`**，`[SOURCE SHA256] c73eaa9c6b32f3942fe0775230456cfd93cd9bc8c42e41400912a1519edc6c8b`，52/52 隔离通过、维度 II/III 秩 `14/14`、维度 IV 非对角 `0.00e+00`、维度 V 四折 `R²=0.99972508`）。
- `python -B -m hybrid_moa_vl_operator_suite.audit.operator_independence_verification --check-log docs/operator_independence_2026-12-23.log`：退出码 **`0`**（`隔离记录与当前源码一致，共 52 项`）。旧归档 `docs/operator_independence_2026-12-21.log` 保留作历史基准，未改动。

### 6.2 仍未覆盖的工程边界

- 多机/多卡 NCCL 分布式通信（当前仅完成单机模拟与 `dist2` Gloo 双进程验证）。
- 真实训练集上的端到端收敛、长期稳定性、断点续训与吞吐/显存压测。
