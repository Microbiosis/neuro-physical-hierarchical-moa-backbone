"""原生计算、自举回退与归档脚本的实际执行检查。"""
import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from hybrid_moa_vl_operator_suite.cpu_gpu_self_bootstrapping_operators import (
    cpu_gpu_self_bootstrapping_operators as boot,
)

engine = boot.SelfBootstrappingCompilerEngine
hp = (0.35, 0.30, 0.25, 0.20, 0.30, 0.15, 0.40)


def _inputs(dtype, device):
    shapes = [(2, 5, 13)] * 5 + [(13,)] * 3 + [(3, 13)] + [(13,)] * 3
    return [torch.randn(size, device=device, dtype=dtype, requires_grad=True) for size in shapes]


@pytest.mark.skipif(not any(shutil.which(cc) for cc in ("clang", "gcc", "cc")), reason="无 C 编译器")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_buffers_and_gradients(dtype, monkeypatch):
    report = engine.execute_three_stage_self_bootstrap()
    assert report["is_native_binary"] and report["binary_fixed_point_match"]
    native = report["stage2"]
    assert native.native_so_path.endswith(".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so")
    args = _inputs(dtype, "cpu")
    fn = boot.FusedCPUGPUSelfBootstrappingFunction.apply
    reference = fn(*args, *hp, None)
    grad = torch.randn_like(reference)
    expected = torch.autograd.grad(reference, args, grad)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "numpy", lambda *_: pytest.fail("原生路径发生数组转换"))
        out = fn(*args, *hp, native)
        actual = torch.autograd.grad(out, args, grad)
    torch.testing.assert_close(out, reference)
    for result, ref in zip(actual, expected):
        torch.testing.assert_close(result, ref)
    with pytest.raises(ValueError):
        native.forward_torch_cpu(*args[:-1], args[-1][:2])


def test_interpreted_fixed_point(monkeypatch):
    monkeypatch.setattr(engine, "_BOOTSTRAPPED_CACHE", {})
    monkeypatch.setattr(shutil, "which", lambda name: None)
    report = engine.execute_three_stage_self_bootstrap()
    assert report["ast_fixed_point_match"] and report["stage2_emitted_by_stage1"]
    assert not report["is_native_binary"]
    src = engine._synthesize_self_hosting_ast_source()
    with pytest.raises(ValueError):
        engine._compile_python_ast_stage_source(src.replace("np.exp", "np.save"), 1, hp)
    tree = ast.parse(Path(boot.__file__).read_text(encoding="utf8"))
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id in ("exec", "eval") for n in ast.walk(tree))


@pytest.mark.skipif(not (torch.cuda.is_available() and boot.HAS_TRITON), reason="需要 CUDA 和 Triton")
def test_cuda_repeated_gradients():
    args = _inputs(torch.float32, "cuda")
    fn = boot.FusedCPUGPUSelfBootstrappingFunction.apply
    out = fn(*args, *hp, None)
    grad = torch.randn_like(out)
    first = torch.autograd.grad(out, args, grad)
    second = torch.autograd.grad(fn(*args, *hp, None), args, grad)
    assert all(torch.equal(a, b) for a, b in zip(first, second))


@pytest.mark.parametrize("script", ["bench_end2end", "build_film"])
def test_archive_smoke(script, tmp_path):
    path = Path(__file__).resolve().parents[1] / "archive" / f"{script}_requires_unified.py"
    subprocess.run([sys.executable, str(path), "--smoke"], cwd=tmp_path, check=True, timeout=100)
