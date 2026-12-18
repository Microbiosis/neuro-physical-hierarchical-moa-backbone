# Lean 形式化审计：仓库中不成立或过强的数学主张

日期：2026-12-11

Lean：4.36.0（仅用核心库，无 Mathlib）

证明文件：[`formal/LeanAudit.lean`](../formal/LeanAudit.lean)

## 0. 结论

本轮找到 **4 条可由 Lean 直接判定为“原命题不成立”的主张**，以及 **1 条源码级精度表述错误**、**1 处文档计数漂移**：

| ID | 原主张 | 判定 | 性质 |
|---|---|---|---|
| F1 | 小角度 Rodrigues 分支是“精确 SO(3) 旋转” | **假**：存在范数严格不守恒的有理数反例 | 精确性造假；误差极小但非零 |
| F2 | Stokes 预处理矩阵处处满足 `det(S)=1`、属于 `Sp(2,R)` | **假**：实际归一化含 `+1e-8`，行列式严格大于 1 | 公式与 P2 测试路径不一致 |
| F3 | 载荷算子每步求的是原动力学的隐式不动点 | **假**：代码求的是投影映射的不动点 | 收敛语义被改写 |
| F4 | Dimension IV 的零交叉灵敏证明架构参数隔离 | **不成立**：零是独立并行求值造成的，属于恒真式 | 审计结论越界 |
| F5 | Schrödinger 求解器“跨所有精度精确幺正” | **假**：高精度计算后回转 `orig_dtype`，舍入会破坏精确范数 | 实数精确性 ≠ 浮点精确性 |
| F6 | 载荷默认图有 22 条边 | **过时**：当前代码是 23 条边 | 文档漂移 |

重要边界：F1 **不能**直接推出整个 Lindblad 算子一定非 CPTP。小角分支事实上可能对应一个极弱的收缩通道；被 Lean 否掉的是“精确 SO(3)/SU(2)/纯度守恒”，以及“P1/P6 已经覆盖这条分支”的暗示。

## 0.1 修复状态（2026-12-11）

- **F1 已修**：Triton 与 PyTorch 前向均改用精确 `sinc` 形式；反向同步系数，并在零轴附近用稳定级数计算导数。
- **F2 已修**：Stage A 先 epsilon 正则化、再精确单位化；P2 新增 `p2_stage_a_symplectic_err`，直接测 forward 所用路径。
- **F3 已修**：求解器文档改为“投影阻尼不动点”，新增 `last_unprojected_residual` 报告原动力学残差。
- **F4 已修**：Dimension IV 改称“并行 harness 参数封装”，明确非对角零由独立求值构造保证，不再冒充组合架构证明。
- **F5 已修**：Schrödinger 文档改为“理想实数算术下幺正；有限精度有可测量漂移”。
- **F6 已修**：载荷子文档边数 22 → 23。

回归测试：`tests/test_formal_audit_regressions.py`（4/4）。

### GPU/Triton 实跑（2026-12-11）

环境：RTX 5070 Laptop GPU、PyTorch `2.14.1+cu132`、Triton `3.9.0`。

- **Lindblad FP64 Triton vs Eager**：前向 `8.882e-16`，`dX=1.776e-15`，`max_dParam=6.217e-15`。
- **Lindblad P1–P6**：最小密度特征值 `+0.02649`，范数漂移 `1.332e-15`，Strang 阶数 `2.00084`，Kraus 误差 `3.732e-16`。
- **Gaussian 四精度 16 梯度对拍**：

| 精度 | 前向误差 | 反向误差 |
|---|---:|---:|
| fp64 | `4.00e-15` | `9.95e-14` |
| fp32 | `5.48e-06` | `9.54e-05` |
| bf16 | `7.81e-03` | `6.25e-02` |
| fp16 | `9.77e-04` | `7.81e-03` |

- **Gaussian 端到端 FP64**：前向 `0.00e+00`，`dX=2.22e-15`，`max_dParam=2.13e-14`。
- **Gaussian P2 Stage A 实际路径**：`||S^T Omega S-Omega|| = 0.00e+00`。

## 1. F1：小角度 Rodrigues 分支不是精确旋转

### 源码主张

- `quantum_resource_phasing_operators.py:361-376`：当 `s = ||v||² < 1e-4` 时，使用 `alpha`、`beta` 的三阶截断泰勒式。
- `quantum_resource_phasing_operators.py:1207-1241`：`_rodrigues_rotate_torch` 自称 “Exact singularity-free SO(3) Rodrigues rotation”。
- `quantum_resource_phasing_operators.py:1410-1423`：模块文档声称 exact CPTP、pure unitary SU(2)、purity/norm conservation。

### Lean 反例

取 `v=(a,0,0)`、`r=(0,1,0)`、`a=1/200`，则 `s=1/40000 < 1e-4`，确实落在小角分支。实现给出：

\[
y'=1-\beta(s)a^2,\qquad z'=\alpha(s)a.
\]

精确旋转要求 `y'^2+z'^2=1`。Lean 证明：

\[
y'^2+z'^2-1=
-\frac{516094208001919999}
{10654203248640000000000000000000000000000000000}
\approx -4.8440432\times 10^{-29}\ne 0.
\]

对应定理：

- `FormalAudit.small_branch_threshold`
- `FormalAudit.small_branch_norm_drift`
- `FormalAudit.small_branch_not_exact_rotation`
- `FormalAudit.small_branch_norm_residual`

### 为什么现有测试抓不到

用 float64 复算同一反例，`norm2-1` 打印为 `0`，因为偏差远低于机器精度。也就是说，这不是“测试阈值太松”，而是**有限精度采样在原理上看不见这个精确性违例**。

### 影响

- “exact SO(3)”应改为 “高阶近似 SO(3)”或换成真正保范数的稳定公式。
- P2 的范数/纯度守恒不能覆盖小角分支；P6 的 Kraus 对拍也没有覆盖 `s<1e-4`。
- 若要把“精确 CPTP”作为定理，必须另证小角分支的 Bloch 球不变性；不能从 Rodrigues 的名字推断。

## 2. F2：实际 Stokes 矩阵不属于 `Sp(2,R)`

### 代码实际公式

`vacuum_zpe_fluctuation_operators.py:1895-1910`：

\[
c_2=\frac{s_x}{\sqrt{s_x^2+s_y^2+10^{-8}}},\qquad
s_2=\frac{s_y}{\sqrt{s_x^2+s_y^2+10^{-8}}}.
\]

于是

\[
q:=c_2^2+s_2^2=
\frac{s_x^2+s_y^2}{s_x^2+s_y^2+10^{-8}}<1.
\]

实际矩阵为

\[
S=
\begin{pmatrix}
\cosh r-\sinh r\,c_2 & -\sinh r\,s_2\\
-\sinh r\,s_2 & \cosh r+\sinh r\,c_2
\end{pmatrix}.
\]

利用 `cosh²r-sinh²r=1`：

\[
\det S=\cosh^2r-\sinh^2r\,q
=1+\sinh^2r(1-q)>1
\quad(\sinh r\ne 0).
\]

### P2 测的是另一个矩阵

`vacuum_zpe_fluctuation_operators.py:2219-2226` 的 P2 使用

\[
c_2=\cos(2\theta),\qquad s_2=\sin(2\theta),
\]

满足 `c_2²+s_2²=1`，所以理想矩阵确实辛。**但这不是 Stage A 实际使用的 epsilon 归一化矩阵。** 这是典型的“判据跑在另一条路径上”。

### Lean 证明

- `FormalAudit.ideal_squeeze_det_eq_one`：理想矩阵行列式为 1。
- `FormalAudit.stokesQ_lt_one`：实际归一化严格小于 1。
- `FormalAudit.actual_squeeze_det_gt_one`：实际矩阵行列式严格大于 1。
- `FormalAudit.actual_squeeze_det_concrete`：有理数 witness，`det(S)-1 ≈ 2.25e-8`。

### 影响

`vacuum_zpe_fluctuation_operators.py:1846` 的注释 “det(S)==1 everywhere” 对实际 forward 不成立。应二选一：

1. 保留 epsilon 防零，但把声明改成“近似辛/正则化辛”；或
2. 先 epsilon 归一化，再除以模长做精确单位化，并让 P2 直接测试 forward 所用的矩阵。

## 3. F3：投影不动点不等于原动力学不动点

### 代码实际语义

`payload/viral_operator.py:197-222` 的迭代核心是：

\[
G(q)=\max(q_t+\Delta t\,F(q),0),
\]

然后对 `G` 做阻尼不动点迭代。收敛条件是 `G(q)=q`。

`docs/payload/DESIGN.md:3-20` 却写成“每一步解一次不动点”，并直接列出未投影的更新律。

### Lean 反模型

取 `q_t=0`、`F(q)=-1`、`dt=1`：

- 投影映射 `G(q)=max(-1,0)=0`，所以 `q=0` 是投影不动点；
- 原动力学 `F(0)=-1\ne 0`，所以 `q=0` 不是原动力学的平衡点。

对应定理：`FormalAudit.projected_fixed_point_need_not_be_original_fixed_point`。

### 影响

- “隐式不动点”应准确写成“投影阻尼不动点”。
- 当前 `converged=True` 只证明投影映射不动，不证明原 ODE 残差为零，也不证明解唯一。
- 若要声称原动力学平衡，应额外检查 `||F(q)||`，并说明投影活跃坐标上的残差如何处理。

## 4. F4：Dimension IV 的零交叉灵敏是求值方式的恒真式

### 审计实际在做什么

`audit/operator_independence_verification.py:225-245`：

- 14 个算子都在**同一个输入 `x`** 上独立执行；
- `bump(j, val)` 只修改第 `j` 个算子的参数；
- 每个输出分别追加，互不作为输入。

因此只要第 `i` 个输出不读取第 `j` 个参数，就有 `Y_i(theta_j')=Y_i(theta_j)`。这不是被验证的架构性质，而是函数签名的直接结果。

此外，该函数导入并调用的是 `*AnalyticalKernels`（`operator_independence_verification.py:59-76`），不是 12 个新第一性原理 `nn.Module` 块。

### Lean 分离见证

`FormalAudit.parallel_cross_talk_zero` 证明并行独立求值的非对角扰动恒为 0；`FormalAudit.serial_cross_talk_can_be_nonzero` 给出串行组合 `y=theta1*(theta0*x)` 的反例：扰动 `theta1` 会改变最终输出。

### 影响

Dimension IV 最多证明：

> 审计 harness 把 14 个旧解析 kernel 独立封装，未共享参数。

它不能证明：

> 真实组合架构中，扰动算子 j 不会改变算子 i 的输出；

也不能直接支撑“标准 MoE 会互相影响、本架构不会”的强结论。要证明后者，必须在**串行/残差/路由组合图**上测交叉灵敏，而不是对 14 个孤立函数测。

## 5. F5：跨精度“精确幺正”表述不成立

`quantum_tidal_operators.py:1488-1491` 声称：

> exact unitarity holds across all precisions

但 `quantum_tidal_operators.py:1527` 最后执行：

```python
return pr.to(orig_dtype), pi.to(orig_dtype)
```

当输入是 fp16/bf16 时，内部即使用 fp32/fp64 精确演化，最终回转低精度也会舍入，范数一般不再严格守恒。正确表述应是：

> 在理想实数算术下保持幺正；有限精度下具有有界、可测量的范数漂移。

## 6. F6：载荷图边数文档漂移

- `docs/payload/README.md` 与 `docs/payload/DESIGN.md` 写“13 状态 / 22 边”。
- 当前 `payload/viral_operator.py:DEFAULT_EDGES` 实测为 **13 状态 / 23 边**，最后一条是 `clearance`。
- 根目录 `docs/VERIFICATION_MATRIX.md` 已写 23 条，说明子文档没有同步。

## 7. 复核命令与结果

```bash
lean formal/LeanAudit.lean
# exit 0，无 sorry，无外部依赖

python hybrid_moa_vl_operator_suite/payload/viral_host_operator.py --check
# 当前宿主层 9/9 PASS；与 ecology 层结论不是同一对象

python -c "from hybrid_moa_vl_operator_suite.payload.viral_operator import DEFAULT_EDGES, STATE_NAMES; print(len(STATE_NAMES), len(DEFAULT_EDGES))"
# 13 23
```

float64 复核 F1 打印 `rodrigues_norm2_minus_1=0`；F2 打印 `stokes_det_minus_1=2.2499999641212298e-08`。前者恰好说明为什么必须用精确算术，后者与 Lean 的有理数 witness 同向。

## 8. 本轮没有证明什么

- 没有证明整个 PyTorch/Triton 实现正确；
- 没有证明所有参数域上的 CPTP、稳定性、收敛性或唯一性；
- 没有把浮点舍入、FFT 误差、GPU 归约顺序形式化；
- 没有修改任何算子源码，只新增审计文件。

因此，本报告否掉的是**过强的数学声明和审计推论**，不是宣布所有算子都错误。
