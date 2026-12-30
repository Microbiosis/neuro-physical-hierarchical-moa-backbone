# 验证矩阵（2026-12-09 升级闭环版）

本仓库当前 **38 个算子/内核模块**。隔离审计按 38 个实现路径核对：`payload/` 9 件与 `schrodinger_wpdu_operators/` 6 件按族导入，其余 23 个路径按单文件导入；`spin_chirality/operator.py` 的测试与格点模块已移至 `tests/physics_checks/spin_chirality/`。[算子问题清单](OPERATOR_ISSUES.md)列出了历史实测与 Lean 规格的对应关系；2026-12-28 的 120 项存量修复与行为契约见 [OPERATOR_REMEDIATION_PLAN.md](OPERATOR_REMEDIATION_PLAN.md) 和 [OPERATOR_CONTRACTS.md](OPERATOR_CONTRACTS.md)。

本表记录**各算子的自检覆盖与实测数值**，以及**哪些数字是实测、哪些是解析模型**。

**2026 年 12 月 18 日复验**　[半精度偏振与自检完整性](OPERATOR_VERIFICATION_GAPS.md)记录回退半径、阈值处的跳变、单位方向及半角相位的局部上界。时滞算子外部基准的重复测量见[对照记录](OPERATOR_VERIFICATION_GAPS.md#control)。精确算术的上界只约束所选分支的局部导数。半精度分量写回后的上界另有误差条件。

---

## 一、逐算子验证覆盖

| 算子 | 自检套件 | 覆盖内容 | 关键实测值 |
|---|---|---|---|
| **12 个第一性原理重构领域算子块**（见下表 §四.2） | P1–P6 物理不变量 + FP64/FP32/FP16/BF16 对拍 + 外部真值基准 | 连续 ODE/DDE/PDE / CPTP GKSL / 辛压缩 / 隐式 IFT / 主动推理 / Wake-Sleep CLS | FP64 误差 $\le 1.33\times 10^{-15}$；外部基准 **5.0×–52.1×** 击败旧版；RTX 5070 提速 **397×–3,689×** |
| **5 个升级基础设施模块**（`physical_wave` / `high_order_pde` / `adaptive_checkpointed` / `distributed_sp` / `deepspeed_plugin`） | `nn.Module` + Triton 前反向对拍 + 2-rank Gloo ZeRO-3 | 52 个 `@triton.jit` 核 100% 实装接线、原生 GPU 反向、真实 $1/N$ ZeRO-3 释放、真 `torch.distributed` | `worker_zero3_gloo.py` 2-rank `SHRINK 60→32 (53.3%)`，`REDUCE_SCATTER worst=0.000e+00`，两轮参数最大差 `1.735e-18` |
| `local_self_modifying_operators` | 12 项 gradcheck + 五维 | 有理 Hebbian + Delta-Oja 快权重 + SRAM 单 launch（已消除线性层 4D OOM） | gradcheck 1e-10~1e-09；`\|Y_seq−Y_sram\| = 2.78e-16`；launches 1024→1（HBM 省 93.4%） |
| `llm_hierarchy_operators` | 三引擎对拍 + Gradcheck + 训练冒烟 | LLM 六算子 × 六空间 + **零原子 FlashAttention-2 分裂反向** | 前向 ≤6.66e-16；整模型 1.22e-15；Gradcheck 参数 6.87e-09；40 步 AdamW loss 4.8293→0.0050 |
| `spin_chirality/operator.py` + 外部物理自检 | **P1–P45 物理自检** | Clifford / SU(2) / Larmor / Ward / 幺正 / 反常 / 1+1D 格点 / Fock / Schwinger / KS 连续极限与光子色散 / `su2_exp` 零轴光滑 / Strang 二阶分裂与时变序列 / `RealSpinChiralityOperator` 与 Procrustes 闭式反演 | 45 项全绿，最大残差 **9.58e-07**；P12 Triton 三重对齐 2.84e-14；P43–P45 残差 1.01e-07 / 1.42e-14 / 5.47e-10 |
| `spin_chirality/lattice4d` | 3+1D 格点指标（P17） | FLSG 单瞬子 Wilson–Dirac 指标 | index = **−1.0**（反瞬子 +1） |
| `nbsc_omega_operator` | 8 项验收 + 无 torch 隔离导入 | 脉冲 + 延迟边 + 肌骨闭环 + `HAS_TORCH` 兜底 | `test_nbsc_omega.py` **8/8 PASS**（无驱动 100 步零脉冲；300 步 1368 脉冲）；无 `torch` 独立导入 PASS |
| `viral_*` + `payload_core` 9 件 | 34 条判据 | 载荷算子族：宿主=模型实例 / 病原=载荷（13 状态 / 23 条默认边） | 宿主 9、生态 5、谱系 6、重组 3、空间 3、通道 4、存活 4（上游 7 套判据，全部 PASS） |
| `moa_operators` | numpy + torch + 块稀疏 Triton | 跨模态 VL 融合 + **块稀疏 FlashAttention Triton 核** + MoE 路由 | 块稀疏核跳过非激活块 HBM，RTX 5070 实测 **777×–863×** 提速；bilinear 2.2e-16 / megakernel 8.9e-16 |
| `moa_triton_kernels` | tile 模拟器 + CUDA fp64/fp32 自检 | Triton 融合核的逐 tile SRAM 复算与实机对拍 | FP64 `4.86e-16 / 8.88e-16`（Megakernel `8.88e-16 / 2.66e-15`）；FP32 `3.58e-07 / 4.77e-07` |
| [薛定谔波粒对偶算子族](OPERATOR_MAP.md#wpdu) | NumPy、PyTorch、符号计算 | 隔离自检、分块能量、随机轨迹、耗散模式、静默路径及复数度量 | `python -B -m pytest -q tests/test_wpdu_repairs.py`，11 项回归通过 |

---

## 二、仓库级验证（每次提交都跑）

| 检查 | 命令 | 结果 |
|---|---|---|
| 净室 smoke test | `python3 smoke_test.py` | **16/16 checks passed**（2026-12-28，38 模块清单与导出自检） |
| 单元测试 | `python -B -m pytest -p no:cacheprovider -q tests` | **355 passed, 244 subtests passed**（2026-12-28 分两次跑完：`333 passed, 208 subtests passed in 831.54s` + `test_b9_acceptance_regressions.py` & `test_operator_audit.py` `22 passed, 36 subtests passed in 13.97s`） |
| Lean 算子目标 | `python -B formal/verify_operator_goals.py --coverage --gates --half --scores --spin --archive docs/operator_independence_2026-12-28.log` | **95 条定理 + 6 组实测断言通过**（2026-12-28，45 项自检 / 298 残差） |
| 补充反例检查 | `python -B tests/check_operator_coverage.py --full-spin --archive docs/operator_independence_2026-12-28.log` | **4 组 0 反例**（2026-12-28，含 CPU/CUDA/Triton 光学路径、45 项 / 298 残差严格自检、隔离方式与子进程结论） |
| P42 全表复算 | `python -B tests/check_spin_tables.py` | [动量标签、30 个色散值和 42 个能隙值](OPERATOR_VERIFICATION_GAPS.md#dispersion)全部通过，最大绝对差分别为 `3.974e-10`、0、`4.956e-13` |
| 序列并行与完整序列对照 | `python -B tests/plugin_acceptance/check_sequence_parallel.py` | 双进程 CPU 四组切分（`4+4`、`3+4`、`0+7`、`7+0`）均通过，最大差 `8.882e-16`，多卡待测 |
| 五维独立性审计 | `python -B -m tests.audit.operator_independence_verification` | [当前五维审计](operator_independence_2026-12-28.log)通过（2026-12-30 重跑），归档 SHA256 `8e0ec9d7…`（源码摘要 `66a975e8…`）与 38 个实现路径核对；`check_wpdu_archive.py` 拒绝 **37/37** 错误归档 |
| 2026-12-29 123 项静态搜查修复回归 | `pytest` + `check_operator_coverage.py --archive` + `verify_operator_goals.py --archive` + `python -O viz/check_gpu_launch.py` | 归档刷新前全量 `pytest`：`640 passed, 1 skipped, 244 subtests passed`（仅 2 项旧摘要校验失败）；刷新后 `test_issue_114`/113 定向复核 `4/4 passed`，`check_operator_coverage.py --archive` **4 组 0 反例**（未加 `--full-spin`），`verify_operator_goals.py --coverage --half --gates --scores --archive` **95 条定理 + 5 组实测断言通过**（未加 `--spin`），`python -O viz/check_gpu_launch.py` **14/14 PASS** |
| 2026-12-29 六条根基重构（R1–R5）收尾回归 | `python -m pytest -q -p no:cacheprovider` + 归档/完整性/独立验收 | 首轮全量 `pytest`：`745 passed, 6 failed, 3 skipped, 240 subtests passed in 845.41s`（6 项失败均在 `tests/test_wpdu_runtime.py`：`test_msa_autograd_and_reference`、`test_split_step_finite_difference` 与 `test_split_step_layouts_and_gradients` 的 4 个 subtest）→ 根因是 `CayleyUnitaryLinear.unitary_matrix` 无条件 `.float()` 把 float64 降成 float32 → 第七期修复后复跑 `python -m pytest -q -p no:cacheprovider`：`747 passed, 3 skipped, 244 subtests passed in 888.32s (0:14:48)`（0 failed），`test_wpdu_runtime.py` **9 passed**；六个验收文件（`test_root_r1` 6、`r2` 21、`r3` 18、`r4a` 31、`r4b` 23、`r5` 17 passed，r5 另有 2 skipped）合计 `116 passed, 2 skipped`；`test_b9_acceptance_regressions` **14 passed**；`operator_independence_verification` exit 0（38/38 隔离、5/5 维度）且 `--check-log` **38 项一致**；`check_wpdu_archive` **38 条通过 / 37 错误变体拒绝**；`check_wpdu_completeness` CPU 与 `--device cuda` 均 **13/13 OK**；`smoke_test` **16/16**；`python -B -O viz/check_gpu_launch.py` **14/14 PASS**；`check_operator_coverage --archive` **4 组 0 反例**（未加 `--full-spin`）；`verify_operator_goals` **95 条定理 + 5 组实测断言**（未加 `--spin`） |
| 双进程 Gloo 分片训练 | `python -B tests/plugin_acceptance/worker_zero3_gloo.py` | 每进程 60 → 32 个元素，14 组梯度，`REDUCE_SCATTER worst=0.000e+00`，`SUM diff=1.332e-15`，连续两次更新最大绝对差 `1.735e-18` |
| 自旋手性严格自检 | `python -B -m tests.physics_checks.spin_chirality --require-full` | **45 项通过，跳过 0 项，最大残差 `9.58e-07`**（2026-12-28） |
| NBSC-Ω 验收 | `python -B tests/plugin_acceptance/test_nbsc_omega.py` | **8/8 通过**（2026-12-28） |
| GPU 前向+反向启动检查 | `python -B viz/check_gpu_launch.py` | **14/14 算子通过**（2026-12-28，`RTX 5070 Laptop GPU` / `torch 2.14.1+cu132`） |
| [Triton 定义与调用统计](OPERATOR_MAP.md) | 扫描算子包的 81 个 Python 文件 | 168 个装饰定义，116 个有显式启动点，50 个仅有直接调用，2 个未见调用 |

### 五维审计的两套口径

| 维度 | 覆盖 | 结果 |
|---|---|---|
| 第一维 · 隔离 | 38 个实现路径 | 23 个单文件导入，15 个整族导入；自检计划逐路径核对 |
| 第二、三维 · 表示及梯度 | 14 路解析算子 | 两种矩阵秩均为 14，最大方差膨胀因子分别为 1.74 和 1.91 |
| 第四维 · 固定扰动 | 逐路加 5 | 14 路最大绝对输出差的最小值 `8.1562e-02`，各路独立求值使非对角项恰为 0 |
| 第五维 · 合成目标 | 四折逐路删减（训练折内拟合归一化统计） | 完整模型 R² 为 0.99971697，等权时 ΔR² 范围为 [+0.02957, +0.04939]。第 14 路零权重负对照为 `−5.62152288e-08` |

原有五维审计的第二至第五维只覆盖 14 路解析算子。另有 12 个真实张量模块的独立实验，结果如下。

### 2026 年 12 月 30 日六组重构复验

本轮覆盖 Windows 单机、CPU 双进程 Gloo 和单张 CUDA 显卡。12 月 29 日的试验保留为历史记录。

- 运行 `python -B -m pytest tests --collect-only -q -p no:cacheprovider` 收集到 47 个测试文件。按文件分为三批，各通过 318、375、85 项，合计 **778 项通过，0 项跳过，另有 244 个子测试通过**。六组专项共 146 项，已计入总数。渲染命令行修正后定向重跑 12 项，未重复计数。
- CPU 半精度自动转换有一条均方根归一化无法使用融合实现的警告，前向和梯度有限性检查通过。双进程序列并行四种切分最大绝对误差为 8.882×10⁻¹⁶。
- 按上表命令运行 `--full-spin` 和 Lean 的 `--spin`。45 项自旋检查产生 298 个残差，4 组反例检查均通过。Lean 检查通过 95 条定理和 6 组实测断言。

| 组别 | 触发条件 | 回归标准与证据 |
|---|---|---|
| [R1 自举与归档](../tests/test_root_r1_bootstrap_infra.py) | 编译目录变化、无编译器、缺少视频编码器、替换填充位置的内容 | 原生二进制可重现，解释路径可自发射。两种浮点精度的原生前向与梯度通过对照。五个场景能绘制，GIF 回读 8 帧。原分类分数最大偏差 0.08931，按有效长度分组后，改写或删除填充位置的偏差为 0。未知模型变体直接报错。 |
| [R2 注意力与聚合](../tests/test_root_r2_llm_moa.py) | 分组注意力、重复索引、左填充、空行和中间空位 | 公开接口反向可用，分块结果与参考值对齐，填充位置不进入停止损失。 |
| [R3 分布式与伴随](../tests/test_root_r3_dist_physics.py) | 保存与恢复的分片数不同，交错调用伴随层，双向通信 | 分片重排恢复数值，错误元数据被拒绝。独立双进程检查中，每进程参数元素从 60 降至 32，连续两次更新最大误差 1.735×10⁻¹⁸。 |
| [R4a 自旋与神经算子](../tests/test_root_r4a_spin_neuro.py) | 八维自旋反演、前缀扰动、重复求导 | 按重建残差验收等价解，覆盖两种规范模式和两种分裂顺序。因果前缀与参数梯度均有回归用例。 |
| [R4b 量子物理算子](../tests/test_root_r4b_quantum_physics.py) | 半精度写回、光滑偏振、未来位置变化 | 检查单位长度、有限梯度和前缀一致性。部分周期层按前缀重算，长序列开销待测。 |
| [R5 波粒算子与数值积分](../tests/test_root_r5_wpdu_payload_audit.py) | 半精度、复数双接口、块内因果、较大时间步 | 诊断保留设备与梯度。四个连续状态模型可选 `method="rk2"`，默认仍为欧拉法。单变量反向采样估计的期望与方差用积分和抽样核验。可选直通估计有偏，方差和稳定性结论限于已测样例。 |

CPU 与 CUDA 的波粒算子完整性各通过 13 项。CUDA 前反向通过 14 项，冒烟检查通过 16 项。算子包 64 个 Python 文件中的 171 个 `forward` 方法均无直接的 `.item()`、`.cpu()`、`.numpy()` 或 `.tolist()` 调用。此扫描不覆盖辅助函数、异常检查或底层线性代数运行时的同步。

#### 12 个真实张量模块的独立性

[扩展审计](../tests/audit/operator_independence_verification.py)和上面的 14 路解析算子审计分别执行。输入为同一批 `3 × 9 × 32` 张量，输入梯度使用相同损失方向。扣除公共恒等分量后，要求两组秩均为 12、最大绝对余弦低于 0.85、最大方差膨胀因子低于 5。CPU 和 CUDA 的结果在下表精度内一致。

| 初始化 | 前向最大绝对余弦 / 方差膨胀因子 | 梯度最大绝对余弦 / 方差膨胀因子 | 严格检查 |
|---|---|---|---|
| 旧默认（Kaiming Uniform，2026-12-30 修复前基线） | 0.70613 / 3.04951 | 0.94889 / 14.48682 | 失败，退出码 1 |
| **当前默认（分块正交 / Xavier 保方差）** | **0.29259 / 1.21252** | **0.65742 / 2.29850** | **通过，退出码 0** |
| 独立样本校准（`--calibrate`） | 0.29259 / 1.18655 | 0.34336 / 1.34884 | 通过，退出码 0 |

1. 根因：8 个采用 `in_proj` / `out_proj` 的残差物理块默认使用 Kaiming Uniform（每次线性映射方差缩为 1/3），导致 `out_proj` 残差分支 RMS 衰减至 `0.059`–`0.220`（`ActiveInferenceMultiAgentBlock` 仅 `0.059`），梯度 90%–98% 被共享 `RMSNorm(x)` 旁路主导。
2. 根基修复（零数据校准、零手工增益表、零前向公式改动）：其中 7 个块采用分块正交保方差初始化（`in_proj` 按物理驱动分块 `nn.init.orthogonal_(chunk, gain=1.0)`、`out_proj` 正交 `gain=1.0`）；`ActiveInferenceMultiAgentBlock` 采用标准 `nn.init.xavier_uniform_`（避免精度门过饱和，同时在 `tulpa` 外部基准取得 `R²=0.9928`、`mse/legacy=0.069`、`mse/uncoupled=0.212`）。同时将 `_FullChiralBoltzBlockNet` 读出头统一为纯规范不变 `[nl, nr, ybt]`（移除 U(1) 随机相位噪声 `out.mean(dim=1)`，5 个种子均值 97.0%、最小值 95.0%）。
3. 两种模式的前向和梯度均满秩 `12/12`，逐块扰动 `12 × 12` 对角元均为正（最小 `0.07441`）、非对角元最大值为 `0`。CPU 与 CUDA 在默认初始化及 `--calibrate` 下均以退出码 `0` 通过严格检查；原始未去恒等分量的最大绝对余弦为默认 `0.95360`（前向）/ `0.97106`（梯度），校准后为 `0.90942` / `0.91457`。
4. 回归保护：`tests/test_root_r5_wpdu_payload_audit.py::test_real_blocks_and_alignment` 已锁定 `assert stats["backward"]["within_thresholds"]`；`python -B -O viz/check_gpu_launch.py` **14/14 PASS**；`tests/audit/operator_independence_verification.py` **38/38 `[ISOLATED PASS]`**；`check_wpdu_archive.py` **38 条通过 / 37 错误变体拒绝**；定向回归 5/5 通过。

```powershell
python -B -m tests.audit.operator_independence_verification --torch-blocks --strict-correlation --device cpu
python -B -m tests.audit.operator_independence_verification --torch-blocks --strict-correlation --calibrate --device cpu
```

将 `cpu` 换成 `cuda` 可复查显卡结果；两条命令当前均返回退出码 `0`。

#### 跨模态实验

`python -B tests/exp_cross_modal_msa_vs_cosine.py` 的真实张量训练在 CUDA 上将对齐损失从 0.085142 降至 0.000198，度量相似性分析距离从 0.489796 降至 0.032560。三种方法各运行三个种子，默认并行，本机一次耗时 14.34 秒。与顺序执行时打印的各项指标一致，可用 `--workers 1` 顺序复核。

加 `--digits` 可运行离线手写数字双视图实验。用 1400 个训练样本、397 个留出样本，准确率为 95.97%。两种视图取自同一图像的奇偶行。完整 SST-2 训练、真实跨模态大规模任务和多卡 NCCL 通信尚未实测。

---

## 三、必须标注「未实测」的项

以下数字是**解析模型推算**，不是实测。源码中已用 `[ANALYTIC MODEL]` / `[MODEL-DERIVED]` 标注：

| 项 | 数字 | 性质 |
|---|---|---|
| `adaptive_checkpointed_adjoint` HBM 节省 | >99.4% | `k·B·L·Dh·4` 公式推算，未分配显存 |
| `high_order_pde_ode` H100 加速 | 627× | Roofline 模型；launch 数（9227→2）是精确计数 |
| `distributed_sequence_parallel` 通信隐藏 | 99.87% | `L_chk·D·flops/peak` 推算，未发起集合通信 |

**与之相对，以下是实测的**：检查点伴随 vs 全轨迹伴随 `8.882e-16` / `3.553e-15`；有限差分梯度 `3.6e-10`~`1.05e-09`；
本次审计的样本秩为 14，独立求值的非对角输出差为 0，合成目标四折 R² 为 0.9997。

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
- **历史重复测量与动态长度**：6 块 × 4 精度（`fp64/fp32/fp16/bf16`）× 4 次重复均精确 `0.00e+00`；`L=65..80` 连续 96 次前反向 `338.97 ms`（`3.53 ms/call`，零重编译）；200 步 6 块显存浸泡 `+0 B` 泄漏。

---

## 五、Triton 兼容性备忘（本仓库踩过的坑）

| 现象 | 结论 |
|---|---|
| `tl.log1p` / `tl.math.log1p` | **不存在**（Triton 3.6 / 3.8 / 3.9）。用 `tl.log(1.0 + tl.exp(-tl.abs(x)))` |
| `libdevice` 的 `exp/cos/sin` 吃 fp16 | **编译期 KeyError: triton.language.float16**。加 `FP64: tl.constexpr` / `ACC: tl.constexpr` 标志，仅低精度升 fp32；**fp32/fp64 必须保持原精度**，否则 1e-13 级断言会降到 fp32 而失败 |
| **Triton 3.9 FP64 浮点常数截断** | 在核内用 Python 浮点与 `tl.constexpr` 相乘（如 `0.5 * DT_STEP` 且 `DT_STEP=0.20`）或传运行时标量会静默截断为 fp32（引入 `2.98e-09` 误差）。必须显式用 `tl.full((), DT_STEP, dtype=ACC)` 与 `tl.full((), 0.5 * DT_STEP, dtype=ACC)` 物化，实测误差精确归零 |
| **`RMSNorm` FP64 累加截断** | 无条件 `x.to(torch.float32)` 会将 `1e-16` 差值在 fp32 舍入边界放大成 `2.38e-07` 跳变。已将 6 个领域模块（量子潮汐、超膜、真空涨落、旧睡眠、手征、皮层脊髓）统一改为 `acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32` |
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
