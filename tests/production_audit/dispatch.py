"""记录本次显卡上真实提交且同步结束的调用。这里的计数不代表性能或全输入正确性。"""
import argparse
from collections import Counter
import contextlib
import copy
import io
import json
import math
import sys
import traceback
from types import SimpleNamespace

import torch

from blocks import build, scaled_error, vjp
from inventory import kernels, modules, sources
from hybrid_moa_vl_operator_suite.adaptive_checkpointed_adjoint_megakernels import adaptive_checkpointed_adjoint_megakernels as adaptive
from hybrid_moa_vl_operator_suite.llm_hierarchy_operators import llm_hierarchy_operators as llm
from hybrid_moa_vl_operator_suite.moa_triton_kernels import moa_triton_kernels as tile
from tests.physics_checks.spin_chirality import physics_audit as spin
from viz import check_gpu_launch as viz
import streams


_EXPECTED_KERNELS = {
    "language": {"_flash_fwd_kernel"},
}


def _kernel_expectation_met(label: str, observed: dict[str, int]) -> bool:
    expected = _EXPECTED_KERNELS.get(label)
    return not expected or bool(expected.intersection(observed))


def compare(mod, shape):
    cpu = mod.float().eval()
    gpu = copy.deepcopy(cpu).cuda()
    x, dy = torch.randn(*shape), torch.randn(*shape)
    ref, a = vjp(cpu, x, dy)
    test, b = vjp(gpu, x.cuda(), dy.cuda())
    if a != b or test.keys() != ref.keys():
        raise ValueError("有梯度的参数集合不一致")
    diffs = {n: scaled_error(u, test[n]) for n, u in ref.items()}
    worst = max(diffs, key=diffs.get)
    return {"max": diffs[worst], "key": worst, "y": diffs["y"], "dx": diffs["dx"]}


def wake_sleep():
    cpu = build("WakeSleepCLSConfig", "WakeSleepConsolidationOp").float()
    gpu = copy.deepcopy(cpu).cuda()
    x, labels = torch.randn(8, 32), torch.arange(8)
    cpu.wake_step(x, labels)
    gpu.wake_step(x.cuda(), labels.cuda())
    before = scaled_error(cpu.M_fast, gpu.M_fast.cpu())
    with torch.no_grad():
        for m in (cpu, gpu):
            c = m.config
            m._apply_shy_glymphatic_downscaling(.5, c.lambda_shy, c.eps_glymph, c.eta_shy_reset)
    after = scaled_error(cpu.M_fast, gpu.M_fast.cpu())
    return {"max": max(before, after), "wake": before, "downscale": after}


def language():
    cfg = llm.LLMHierarchyConfig(dim=64, n_heads=4, n_kv_heads=2, n_layers=1,
                                 ffn_dim=128, vocab_size=257, flash_min_len=192)
    from tests.physics_checks import llm_hierarchy_operators as llm_check
    values = llm_check._check_triton_equivalence(cfg)
    if not values.pop("available"):
        raise RuntimeError("未启用融合实现")
    model = llm.LLMHierarchyOperator(cfg).double().cuda()
    ids = streams.tokens(SimpleNamespace(device="cuda"), size=193)
    y, _ = model(ids)
    y[:, -1].square().mean().backward()
    if not bool(torch.isfinite(y).all()) or any(p.grad is not None and not torch.isfinite(p.grad).all()
                                               for p in model.parameters()):
        raise ValueError("语言模型的输出或参数梯度存在非有限值")
    return {"max": max(float(v) for v in values.values())}


def spin_cases():
    values = {**spin._check_sequence_triton(), **spin._check_strang_time_dependent()}
    if not values or any(k.startswith("skipped") for k in values):
        raise ValueError("自旋检查未完整执行")
    return {"max": max(abs(float(v)) for k, v in values.items() if not k.endswith("_magnitude"))}


def tiles():
    from tests.audit.operator_independence_verification import _check_cli_output
    from tests.physics_checks import moa_triton_kernels as tile_check
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tile_check.run_triton_kernel_verification()
    _check_cli_output(buf.getvalue())
    return {"self_test": True}


def chunked():
    from probe import Evidence
    e = Evidence("cuda")
    streams.chunks(e)
    if any(r["status"] != "通过" for r in e.rows):
        raise ValueError("分块对照失败")
    return {"max": max(r.get("error", r.get("input_gradient_error")) for r in e.rows)}


def jobs():
    for idx, (name, *_) in enumerate(viz.OPS):
        yield name, lambda i=idx: compare(viz.build(i, "cpu"), (2, 24, 64))
    for name in ("AdaptiveCrankNicolsonIMEX2DModule", "AdaptiveEmbeddedRK21ZPEWaveModule",
                 "AdaptiveDBIGaugeMembraneModule"):
        yield name, lambda n=name: compare(getattr(adaptive, n)(d_model=32), (2, 16, 32))
    yield "wake_sleep", wake_sleep
    yield "language", language
    yield "spin_cases", spin_cases
    yield "tiles", tiles
    yield "chunked", chunked


def main():
    from triton.runtime.jit import JITFunction

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=[name for name, _ in jobs()])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("需要显卡")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original = JITFunction.run
    counter = Counter()
    files = sources()
    names = [r["name"] for p in modules(files) for r in kernels(files[p]) if r["launch"]]
    if len(set(names)) != len(names):
        raise RuntimeError("有同名内核，需改用完整模块名")

    def observe(self, *a, **kw):
        result = original(self, *a, **kw)
        if not kw.get("warmup", False) and self.fn.__name__ in names:
            counter[self.fn.__name__] += 1
        return result

    failed = False
    JITFunction.run = observe
    try:
        for label, job in jobs():
            if args.only and label not in args.only:
                continue
            counter.clear()
            torch.manual_seed(20261220)
            try:
                detail = job()
                torch.cuda.synchronize()
                high = detail.get("max", 0.)
                ok = (
                    bool(counter)
                    and _kernel_expectation_met(label, counter)
                    and math.isfinite(high)
                    and high < 1e-4
                )
                row = {"name": label, "pass": ok, **detail, "kernels": dict(sorted(counter.items()))}
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                row = {"name": label, "pass": False, "error": f"{type(exc).__name__}: {exc}"}
            failed |= not row["pass"]
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    finally:
        JITFunction.run = original
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
