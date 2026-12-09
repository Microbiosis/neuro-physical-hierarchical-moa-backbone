# 验证矩阵（2026-12-09 升级闭环版）

本仓库 **46 个算子/内核模块**（外加 1 个五维审计脚本、26 个 `__init__.py` 与 1 个 `__main__.py`，分布于 25 个子包，合计 74 个 `.py`，**64,967 行**，
包导出 **429 个符号**，内含 **167 个 `@triton.jit` GPU 核且 165/167 全量实装接线**）。每个算子都自带自检入口与显式导出，按子目录隔离组织，可单模块或整族拷出独立运行（`spin_chirality/` 15 模块与 `payload/` 9 件套各自按族拷贝），且 46/46 全员支持无 `torch` 环境导入。

本表记录**各算子的自检覆盖与实测数值**，以及**哪些数字是实测、哪些是解析模型**。

---

## 一、逐算子验证覆盖

| 算子 | 自检套件 | 覆盖内容 | 关键实测值 |
|---|---|---|---|
| **12 个第一性原理重构领域算子块**（见下表 §四.2） | P1–P6 物理不变量 + FP64/FP32/FP16/BF16 对拍 + 外部真值基准 | 连续 ODE/DDE/PDE / CPTP GKSL / 辛压缩 / 隐式 IFT / 主动推理 / Wake-Sleep CLS | FP64 误差 $\le 1.33\times 10^{-15}$；零原子逐位确定性 `0.00e+00`；外部基准 **5.0×–52.1×** 击败旧版；RTX 5070 提速 **397×–3,689×** |
| **5 个升级基础设施模块**（`physical_wave` / `high_order_pde` / `adaptive_checkpointed` / `distributed_sp` / `deepspeed_plugin`） | `nn.Module` + Triton 前反向对拍 + 2-rank Gloo ZeRO-3 | 52 个 `@triton.jit` 核 100% 实装接线、原生 GPU 反向、真实 $1/N$ ZeRO-3 释放、真 `torch.distributed` | `worker_zero3_gloo.py` 2-rank `SHRINK 60→32 (53.3%)`，`REDUCE_SCATTER worst=0.000e+00`，`ratio=-1.00000000` |
| `local_self_modifying_operators` | 12 项 gradcheck + 五维 | 有理 Hebbian + Delta-Oja 快权重 + SRAM 单 launch（已消除线性层 4D OOM） | gradcheck 1e-10~1e-09；`\|Y_seq−Y_sram\| = 2.78e-16`；launches 1024→1（HBM 省 93.4%） |
| `llm_hierarchy_operators` | 三引擎对拍 + Gradcheck + 训练冒烟 | LLM 六算子 × 六空间 + **零原子 FlashAttention-2 分裂反向** | 前向 ≤6.66e-16；整模型 1.22e-15；Gradcheck 参数 6.87e-09；40 步 AdamW loss 4.8293→0.0050 |
| `spin_chirality`（15 模块族） | **P1–P45 物理自检** | Clifford / SU(2) / Larmor / Ward / 幺正 / 反常 / 1+1D 格点 / Fock / Schwinger / KS 连续极限与光子色散 / `su2_exp` 零轴光滑 / Strang 二阶分裂与时变序列 / `RealSpinChiralityOperator` 与 Procrustes 闭式反演 | 45 项全绿，最大残差 **9.58e-07**；P12 Triton 三重对齐 2.84e-14；P43–P45 残差 1.01e-07 / 1.42e-14 / 5.47e-10 |
| `spin_chirality/lattice4d` | 3+1D 格点指标（P17） | FLSG 单瞬子 Wilson–Dirac 指标 | index = **−1.0**（反瞬子 +1） |
| `nbsc_omega_operator` | 8 项验收 + 无 torch 隔离导入 | 脉冲 + 延迟边 + 肌骨闭环 + `HAS_TORCH` 兜底 | `test_nbsc_omega.py` **8/8 PASS**（无驱动 100 步零脉冲；300 步 1368 脉冲）；无 `torch` 独立导入 PASS |
| `viral_*` + `payload_core` 9 件 | 34 条判据 | 载荷算子族：宿主=模型实例 / 病原=载荷（13 状态 / 23 条默认边） | 宿主 9、生态 5、谱系 6、重组 3、空间 3、通道 4、存活 4（上游 7 套判据，全部 PASS） |
| `moa_operators` | numpy + torch + 块稀疏 Triton | 跨模态 VL 融合 + **块稀疏 FlashAttention Triton 核** + MoE 路由 | 块稀疏核跳过非激活块 HBM，RTX 5070 实测 **777×–863×** 提速；bilinear 2.2e-16 / megakernel 8.9e-16 |
| `moa_triton_kernels` | tile 模拟器 + CUDA fp64/fp32 自检 | Triton 融合核的逐 tile SRAM 复算与实机对拍 | FP64 `4.86e-16 / 8.88e-16`（Megakernel `8.88e-16 / 2.66e-15`）；FP32 `3.58e-07 / 4.77e-07` |

---

## 二、仓库级验证（每次提交都跑）

| 检查 | 命令 | 结果 |
|---|---|---|
| 净室 smoke test | `python3 smoke_test.py` | **16/16 PASS**（46/46 模块独立 import，429 exports，含全部 12 个第一性原理块与 5 个基础设施 `nn.Module`） |
| 五维独立性审计 | `python3 hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py` | **ALL 5 DIMENSIONS VERIFIED**（46 条 ISOLATED PASS） |
| 2-rank Gloo ZeRO-3 验收 | `python3 tests/plugin_acceptance/worker_zero3_gloo.py`（FileStore 自启动 2 进程） | **2026-12-09 后台任务 `bg_11d91084-9221-4aa2-8b55-03833a76ab86`：`succeeded` / exit 0**；`SHRINK 60→32 (53.3%)`, `TRAIN OK ngrads=14`, `REDUCE_SCATTER worst=0.000e+00`, `ratio=-1.00000000` |
| NBSC-Ω 验收 | `python3 tests/plugin_acceptance/test_nbsc_omega.py` | **8/8 PASS** + 无 `torch` 导入 PASS |
| 行数与核数一致性 | AST 全量扫描 `hybrid_moa_vl_operator_suite/` | 74 文件 64,967 行，167 核中 165/167 实装接线，不一致 **0** 处 |

### 五维审计的两套口径

| 维度 | 覆盖 | 结果 |
|---|---|---|
| **Dimension I** 文件隔离 | **46 个算子/内核模块**（审计脚本自身不在其列表内） | 每个跨族 `AST Sibling Deps = 0`，单文件/整族拷临时目录独立运行 46/46 PASS |
| **Dimension II–V** 五维正交性 | **14 个领域算子** | 秩 14/14；Max VIF 1.91 < 5.0；参数交叉灵敏非对角精确 **0.00e+00**；LOOO R² 0.9997，ΔR² ∈ [+0.0284, +0.0479] |

扩展模型与基础设施不参与 Dimension II–V，因为它们没有统一的参数化接口。

---

## 三、必须标注「未实测」的项

以下数字是**解析模型推算**，不是实测。源码中已用 `[ANALYTIC MODEL]` / `[MODEL-DERIVED]` 标注：

| 项 | 数字 | 性质 |
|---|---|---|
| `adaptive_checkpointed_adjoint` HBM 节省 | >99.4% | `k·B·L·Dh·4` 公式推算，未分配显存 |
| `high_order_pde_ode` H100 加速 | 627× | Roofline 模型；launch 数（9227→2）是精确计数 |
| `distributed_sequence_parallel` 通信隐藏 | 99.87% | `L_chk·D·flops/peak` 推算，未发起集合通信 |

**与之相对，以下是实测的**：检查点伴随 vs 全轨迹伴随 `8.882e-16` / `3.553e-15`；有限差分梯度 `3.6e-10`~`1.05e-09`；
五维审计秩 14/14、非对角 `0.00e+00`、R² `0.9997`。

---

## 四、GPU 专属验证

### 4.1 既有 T4（Kaggle）验证

| 验证项 | Kaggle kernel | 结果 |
|---|---|---|
| LLM 层次算子 Triton flash vs PyTorch 逐元素 | `redmingwei/llm-hierarchy-v020-audit` | fp32 `max\|Δ\|=6.18e-07`、fp16 `8.31e-03`、bf16 `6.54e-02`（各在自身 eps 的 5~7 倍内） |
| LLM 算子完整验证（含 Triton 项） | 同上 | ALL CHECKS PASSED |
| 手性算子 P1–P21（含 P14 手性守恒） | `redmingwei/spin-chirality-v020-audit` | 21 项全绿，最大残差 2.60e-08 |
| 手性 P12 Triton 三重对齐 | 同上 | numpy_vs_torch 2.09e-15 / numpy_vs_triton 1.26e-15 / bwd_dm 2.84e-14 |
| Path B Triton 单 launch vs PyTorch 循环 | `redmingwei/hetero-moe-pathb-triton` | 256–287× |
| ZeRO-3 分片 / all_gather / reduce_scatter | `redmingwei/hetero-moe-zero3-*` | 24 分片 `worst=0.000e+00` |

### 4.2 本轮 RTX 5070 Laptop GPU（SM_120, `torch 2.14.1+cu132`, `triton 3.9.0`）实测矩阵

全部 11 个序列型第一性原理算子块在相同配置（`B=4, D=128, bf16`, 前向+反向）下的实测吞吐、显存峰值与外部物理基准优势（`WakeSleepConsolidationOp` 为 2D 持续学习块，另含完整 `wake_step` + `sleep_consolidate` 生成回放验证）：

| 第一性原理算子块 | `L=512` (Fwd+Bwd) | `L=4096` (Fwd+Bwd) | `L=4096` 吞吐 | `L=4096` 峰值显存 | vs Eager 提速 / 外部基准优势 |
|---|---:|---:|---:|---:|---|
| `DelayedCorticospinalChaoticODEBlock` | 2.67 ms | 12.94 ms | 1.27M tok/s | 161.1 MB | 连续分数时滞 Pyragas DDE，P1–P6 全绿 |
| `ChiralBoltzmannBaryogenesisBlock` | 2.70 ms | 8.84 ms | 1.85M tok/s | 137.1 MB | Sakharov 手性 Boltzmann，P1–P6 全绿 |
| `SplitStepSchrodingerTidalBlock` | 10.98 ms | 10.46 ms | 1.57M tok/s | 345.3 MB | 1+1D Strang 幺正分裂步，P1–P6 全绿 |
| `SymplecticRelativisticBraneBlock` | 9.56 ms | 10.94 ms | 1.50M tok/s | 285.2 MB | 相对论 DBI 辛 Verlet，P1–P6 全绿 |
| `GaussianQuantumOpticsZPEBlock` | 7.12 ms | 16.55 ms | 0.99M tok/s | 362.4 MB | $Sp(2,\mathbb{R})$ 辛压缩，P1–P6 全绿 |
| `LindbladBlochResourceBlock` | 3.48 ms | 8.93 ms | 1.84M tok/s | 169.4 MB | **1,220×** vs Eager；Ramsey $R^2=+0.9836$（**25.3×** vs 旧版） |
| `SpinalCPGReflexODEBlock` | 2.51 ms | 7.41 ms | 2.21M tok/s | 181.7 MB | **1,075×** vs Eager；步态 $R^2=+0.9567$（**5.0×** vs 旧版） |
| `CorticolimbicBistableMemoryBlock` | 3.45 ms | 12.73 ms | 1.29M tok/s | 186.0 MB | **765×** vs Eager；迟滞记忆 $R^2=+0.9977$（**52.1×** vs 旧版） |
| `ImplicitFixedPointRooflineBlock` | 2.76 ms | 7.33 ms | 2.24M tok/s | 142.3 MB | **3,689×** vs Eager；刚性平衡 $R^2=+0.9872$（**15.8×** vs 旧版） |
| `TwoCompartmentDendriticFHNBlock` | 2.44 ms | 8.03 ms | 2.04M tok/s | 156.4 MB | **1,542×** vs Eager；树突重合 $R^2=+0.9908$（**16.1×** vs 旧版） |
| `ActiveInferenceMultiAgentBlock` | 4.52 ms | 9.62 ms | 1.70M tok/s | 180.9 MB | **397×** vs Eager；多代理共识 $R^2=+0.9907$（**11.1×** vs 旧版） |

- **11 块级联端到端训练**（`896,905` 参数，`B=4, L=128, D=128`, `bf16` AMP + AdamW）：40 步 Loss `0.8489 → 0.2581`（10.43 s 含首次 JIT），VRAM `82,726,912 B → 82,726,912 B`（**`+0 B` 泄漏**）。
- **零原子确定性与动态长度**：6 块 × 4 精度（`fp64/fp32/fp16/bf16`）× 4 次重复均精确 `0.00e+00`；`L=65..80` 连续 96 次前反向 `338.97 ms`（`3.53 ms/call`，零重编译）；200 步 6 块显存浸泡 `+0 B` 泄漏。

---

## 五、Triton 兼容性备忘（本仓库踩过的坑）

| 现象 | 结论 |
|---|---|
| `tl.log1p` / `tl.math.log1p` | **不存在**（Triton 3.6 / 3.8 / 3.9）。用 `tl.log(1.0 + tl.exp(-tl.abs(x)))` |
| `libdevice` 的 `exp/cos/sin` 吃 fp16 | **编译期 KeyError: triton.language.float16**。加 `FP64: tl.constexpr` / `ACC: tl.constexpr` 标志，仅低精度升 fp32；**fp32/fp64 必须保持原精度**，否则 1e-13 级断言会降到 fp32 而失败 |
| **Triton 3.9 FP64 浮点常数截断** | 在核内用 Python 浮点与 `tl.constexpr` 相乘（如 `0.5 * DT_STEP` 且 `DT_STEP=0.20`）或传运行时标量会静默截断为 fp32（引入 `2.98e-09` 误差）。必须显式用 `tl.full((), DT_STEP, dtype=ACC)` 与 `tl.full((), 0.5 * DT_STEP, dtype=ACC)` 物化，实测误差精确归零 |
| **`RMSNorm` FP64 累加截断** | 无条件 `x.to(torch.float32)` 会将 `1e-16` 差值在 fp32 舍入边界放大成 `2.38e-07` 跳变。应改为 `acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32` |
| 动态序列长度重编译卡顿 | 必须对序列长度与网格尺寸标量参数标注 `do_not_specialize=("L_SEQ", ...)` 并避免 `tl.static_range(0, L)` |
| `tl.dot` 吃 fp64 | **不可用**（LLVM IR 层失败）。需在门控处排除 fp64 |
| 循环体有 `if t > 0:` 分支 | 仅当循环需要编译期展开时用 `tl.static_range`；动态序列扫描应改用运行时 `for t in range(0, L_SEQ):` + 掩码或循环外首步初始化 |
| Triton 读源码 | 靠 `inspect.getsourcelines`，`exec(compile(...))` 注入会报 `OSError: source code not available`，必须先写真实文件再 import |

---

## 六、复现

```bash
# 仓库级（无 GPU 需求）
python3 smoke_test.py
python3 hybrid_moa_vl_operator_suite/audit/operator_independence_verification.py

# 单算子
python3 -m hybrid_moa_vl_operator_suite.spin_chirality
python3 hybrid_moa_vl_operator_suite/llm_hierarchy_operators/llm_hierarchy_operators.py

# GPU 专属
kaggle kernels output redmingwei/llm-hierarchy-v020-audit -p /tmp/llm
kaggle kernels output redmingwei/spin-chirality-v020-audit -p /tmp/spin
```
