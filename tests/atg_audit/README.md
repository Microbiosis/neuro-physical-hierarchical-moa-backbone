# ATG 审计探针与回归测试

本目录收录面向本仓库算子套件的 **Arithmetic Tensor Geometry (ATG)** 诊断探针与阻断级修复回归测试。完整结论、硬件/通信端口图、53 模块审计矩阵及修复前后实测对照见 [docs/ATG_AUDIT.md](../../docs/ATG_AUDIT.md)。

## 文件说明

| 文件 | 性质 | 作用 |
| --- | --- | --- |
| `labels.py` | 诊断探针 | 在可识别共享指标张量上测量 `three_sites`（三端双线性 + 蝶形混合）、`butterfly`（秩坍缩与 `b3_logits` 奇异值）、`modality`（离散混合基线，以及连续整层在零/相等/单侧生成元下的半群复合误差）及 `mps`（站点顺序对切口秩的影响）。 |
| `interfaces.py` | 诊断探针 | 检查前向/伴随/接口契约：`additive_mask`（A2）、`batch_state`（A5）、`local_pole`（A4）、`newton`（A3）、`router`（A1）、`common_support`（A6）、`wave_readout`（A8）、`interleaving`（A9）。 |
| `cuts.py` | 诊断探针 | 对 14 个解析核及 PyTorch 模块执行序列中点雅可比切口扫描（`r6`/`r9`/`r99`/范数与前后翻转响应）。 |
| `test_atg_regressions.py` | 自动化回归 | 针对 A1、A2、A3、A4、A5、A11 的 `pytest` 回归断言（CPU + CUDA/Triton）以及核心 `labels` 不变量检查。 |

## 运行方式

```powershell
# 运行阻断级修复回归测试
$env:PYTHONUTF8 = "1"
pytest -p no:cacheprovider -q tests/atg_audit/test_atg_regressions.py

# 复现诊断探针（仅读取 JSON 输出，不修改仓库）
@'
import json, sys, torch
sys.path.insert(0, "tests/atg_audit")
import labels, interfaces, cuts
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(json.dumps({
    "three_sites": labels.three_sites(),
    "router": interfaces.router(dev),
    "newton": interfaces.newton(dev),
    "local_pole": interfaces.local_pole(dev),
}, ensure_ascii=False, indent=2))
'@ | python -B -
```
