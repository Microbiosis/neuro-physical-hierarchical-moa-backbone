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


def test_gif_without_ffmpeg(monkeypatch, tmp_path):
    from PIL import Image
    from viz import render_film as film
    import numpy as np

    np.savez(tmp_path / "data.npz", value=1.)
    monkeypatch.setattr(film, "DATA", tmp_path / "data.npz")
    monkeypatch.setattr(film, "OUTDIR", str(tmp_path))
    monkeypatch.setattr(film, "CH", [])
    monkeypatch.setattr(film, "SCENES", [])
    monkeypatch.setattr(film, "FPS", 1)
    monkeypatch.setattr(film, "DPI", 30)
    monkeypatch.setattr(film, "sc_open", lambda fig, t, d: fig.text(.25, .5, str(t)))
    monkeypatch.setattr(film, "sc_end", lambda fig, t, d: fig.text(.5, .5, str(t)))
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setenv("MOA_RENDER_GIF_FALLBACK", "1")
    film.main()
    with Image.open(tmp_path / "v12_mechanism.gif") as gif:
        assert gif.n_frames == 8 and gif.info["duration"] == 1000


def test_capture_can_render_every_scene(monkeypatch, tmp_path):
    from archive import build_film_requires_unified as builder
    from viz import render_film as film
    import numpy as np

    config = dict(builder.CFG, d_model=32, n_heads=4, num_local_groups=4, local_rank=2,
                  num_extra_dims=3, num_cross_modal_anchors=4, num_vacuum_modes=4,
                  num_dream_anchors=4, num_tulpas=2)
    for name, value in dict(GPU=False, D=32, B=2, L=6, CFG=config, DATA=tmp_path / "data.npz").items():
        monkeypatch.setattr(builder, name, value)
    builder.capture()
    with np.load(builder.DATA) as data:
        assert data["diag_stage4_bootstrap_fixed_point"] == 1.
        assert np.isfinite(data["timing_ms"]).all() and len(data["timing_ms"]) == 14
        assert data["jacobian"].shape == (14, 14)
        for draw in film.SCENES:
            fig = film.new_fig()
            try:
                draw(fig, .5, data)
                fig.canvas.draw()
            finally:
                film.plt.close(fig)


class _EmbeddingBackbone(torch.nn.Embedding):
    def forward(self, input_ids, attention_mask):
        from types import SimpleNamespace
        return SimpleNamespace(last_hidden_state=super().forward(input_ids))


@pytest.mark.parametrize("variant", ["cortex", "full"])
def test_archive_classifier_padding(variant):
    from archive.bench_end2end_requires_unified import Model

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(100)
        config = dict(n_heads=4, num_anchors=4, num_groups=4, local_rank=2)
        if variant == "full":
            config = dict(n_heads=4, num_cross_modal_anchors=4, num_local_groups=4,
                          local_rank=2, top_k_proposers=2, num_vacuum_modes=4, num_extra_dims=3,
                          num_tulpas=2, num_isa_anchors=4, num_dream_anchors=4)
        model = Model(_EmbeddingBackbone(12, 32), variant, 32, 2, config).eval()
        ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 0]])
        mask = ids.ne(0)
        logits, aux, metrics = model(ids, mask.long())
        changed = model(ids.masked_fill(~mask, 11), mask.long())
        for a, b in [(logits, changed[0]), (aux, changed[1]),
                     (metrics["proposal_importance"], changed[2]["proposal_importance"])]:
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        short = model(ids[:, :-1], mask[:, :-1])
        torch.testing.assert_close(logits, short[0], rtol=0, atol=0)
        torch.testing.assert_close(aux, short[1], rtol=0, atol=0)
        (logits.square().mean() + aux).backward()
        assert model.backbone.weight.grad is None
        assert torch.isfinite(model.head.net[-1].weight.grad).all()


def test_archive_unknown_variant():
    from archive.bench_end2end_requires_unified import Model

    with pytest.raises(ValueError, match="variant"):
        Model(_EmbeddingBackbone(12, 32), "ful", 32, 2, {})
