# 生产适用性审查的重放方法

面向提交 `9f011b898ce207fb0384a1b474b3422ebca1c367`。先读[问题、范围和处置](../../docs/PRODUCTION_REVIEW.md)以及[本次运行记录](../../docs/production_audit/EVIDENCE.md)。所有命令从仓库根目录运行。若在其他检出目录重放，请保留该提交的源码，并把本目录放到相同位置。历史对照需要本地有完整 Git 历史。

## 最短复现

先运行 CPU 探针。如果只检查某个方向，可用第二到第五条命令。

```sh
python -B tests/production_audit/probe.py
python -B tests/production_audit/probe.py --only cross
python -B tests/production_audit/probe.py --only streams
python -B tests/production_audit/probe.py --only numerics
python -B tests/production_audit/probe.py --only controls
python -B tests/production_audit/distributed.py
python -B tests/production_audit/replay.py
```

`probe.py` 按项打印 JSON。0 为所选断言通过，1 为反例，2 为运行异常或参数错误。“观察”单列调用条件，例如传整数掩码、复用输入或只读诊断。出现反例时脚本仍会运行后续独立项。相同问题的多个样例、不同设备上的复现和原因对照不能相加作为独立缺陷数。其他入口的退出码按各自实现解释，须核对子项。

- `cross.py` 覆盖混合方向、输入形状、耗散参数、秩和密度矩阵投影。
- `streams.py` 对比分块与完整序列、前后段梯度、填充、静态及动态缓存。
- `numerics.py` 检查旋转精度、分片读权重、恢复与注意力峰值。将 `--device cuda` 传给 `probe.py` 才记录显存。
- `controls.py` 单独复核时间偏移、缓冲区生命周期、指数精度和诊断门。
- `distributed.py` 临时文件会合两个 Gloo 进程，检查只读前向、不同参数的缺失梯度和独立序列并行模块。单机 CPU 即可。
- `replay.py` 重放 16 段仓库文本，运行最多 16 步小型优化及 128 步缓存检查。使用固定初值和合成目标。提前发现训练损失非有限时停止该用例。
- `blocks.py` 比较方向导数、独立样本、CPU 与显卡的输出、输入和有梯度的参数。`--cuda` 模式在显卡调用时记录 Triton 名称，`--length 32` 可重复另一组长度。两维的睡眠块维持其专用输入。
- `norm_devices.py` 对五个领域块分别用长度 17 和 32 核对 CPU、CUDA 双精度误差。原样、只改输出端、同时保留两端双精度的结果分别记录。退出码按保留全部归一化双精度的对照判断。
- `dispatch.py` 追加 22 组显卡用例。捕捉实际提交的非预热调用，逐组同步后记账，在进程结束前恢复原调用方法。计数不用于性能排名。
- `inventory.py --minimal` 屏蔽 PyTorch、SciPy 和 Triton 做整包导入，`--history` 独立统计源码及历史摘要。不能用导入代替数值自检。

## 留存每条命令的原始结果

复核环境为 Windows、Python 3.12.10、NumPy 2.5.1、SciPy 1.18.1、SymPy 1.14.0、pytest 9.1.1、PyTorch 2.14.1+cu132、triton-windows 3.9.0.post30。显卡为 RTX 5070 Laptop GPU，驱动 610.88。设备专用项要求可用的 CUDA 和 Triton。单机通信项要求 PyTorch 支持 Gloo。无需访问外部数据集。

下面按组独立执行，每行的非零退出码都应保留。输出目录可以换成仓库外的任意新目录。组内会串行继续，不覆盖同名证据。同一目录重复某组时，请换一个新目录。不要使用 Python 优化模式，它会去掉项目中部分断言。

```sh
python -B tests/production_audit/run_review.py baseline --out review
python -B tests/production_audit/run_review.py sample controls replay --out review
python -B tests/production_audit/run_review.py plugin --out review
python -B tests/production_audit/run_review.py regression spin --out review
python -B tests/production_audit/run_review.py lean --out review
python -B tests/production_audit/run_review.py full --out review
python -B tests/production_audit/run_review.py isolation --out review
python -B tests/production_audit/history.py --out review
python -B tests/production_audit/isolation.py --validate review/audit_expanded.log
```

每条子命令的 `.log` 保存标准输出和错误输出，`.meta` 保存起始时间、用时、命令、提交、内容摘要与退出码。最后一行另行执行，仅在扩充后的五维检查完整结束后运行。`--only` 可指定某组内的命令名，例如 `python -B tests/production_audit/run_review.py regression --only pytest --out review-unit`。未筛选的大组包含耗时的自旋格点、临时目录导入和辅助编译，建议按上面顺序错开。

`history.py` 用 Git 归档在临时目录重建两份旧源码，放入同一份 13 项检查，且不切换当前分支。历史版本的失败是复现结果。`isolation.py` 仅在当前进程扩充清单。要快速定位原问题，可分别运行以下两条。

```sh
python -B tests/production_audit/isolation.py --family --original
python -B tests/production_audit/isolation.py --family
```

`--family` 把第一维限定为该模块族，后四维仍使用原 14 路判据，完整清单应使用不带该参数的版本。控制实验生成的日志不能直接替换仓库正式归档。

## 形式化核对

`lean` 组使用可从命令行调用的 Lean 4.37.1。另有 16 份证明需要 Mathlib v4.37.0 和 Lean 4.37.0。复核使用 Mathlib 提交 `b19a33d`。下面以 PowerShell 为例使用单独的 Mathlib 工作区，请按本地实际位置设置 `$mathlib`。

```powershell
$repo = (Get-Location).Path
$mathlib = 'D:\mathlib4'
$proofs = Join-Path $repo 'tests/production_audit/lean_extra.py'
$imports = python -B $proofs --imports
if ($LASTEXITCODE -ne 0) { throw '列举依赖失败' }
Push-Location -LiteralPath $mathlib
try {
    lake exe cache get @imports
    if ($LASTEXITCODE -ne 0) { throw '依赖准备失败' }
    lake env python -B $proofs
    if ($LASTEXITCODE -ne 0) { throw '证明或公理核对失败' }
} finally {
    Pop-Location
}
```

原命令 `python -B formal/verify_wpdu.py --imports` 仍用于发现漏项。附加脚本只在进程中登记已核实的 8 个名称，依旧调用仓库原有的严格编译与公理检查。不能据此推断底层浮点计算满足精确实数或复数定理。

## 误差口径

数值阈值服务于这次对照。双精度常规分块为 10⁻⁹，含内部降精度的续算为 10⁻⁵，双进程更新为 10⁻¹²，序列并行为 10⁻¹⁰。跨设备块检查以最大绝对差除以 1 与两边最大幅值中的最大值，双精度阈值为 10⁻⁸，单精度为 10⁻⁴。中心差分的默认步长和误差阈值均为 10⁻⁵。旋转的双精度、单精度、低精度分别取 10⁻¹⁰、10⁻⁴、0.01。显存、末位浮点数以及随机权重可能随平台而变。精确设备和真实频率应另作验收。
