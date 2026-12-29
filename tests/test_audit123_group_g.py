"""Regression tests for Static Audit 123 Group G (#99-104, #107-109, #114-122)."""

from __future__ import annotations

import ast
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import smoke_test  # noqa: E402
from hybrid_moa_vl_operator_suite.cpu_gpu_self_bootstrapping_operators import (  # noqa: E402
    cpu_gpu_self_bootstrapping_operators as boot,
)
from tests.audit import operator_independence_verification as independence  # noqa: E402
from tests.physics_checks.spin_chirality import physics_audit as spin_audit  # noqa: E402
from viz import check_gpu_launch as gpu_check  # noqa: E402


def _zero_grad_dict(*args):
    return {
        "d_xx86": np.zeros_like(args[0]),
        "d_xarm": np.zeros_like(args[1]),
        "d_xrv": np.zeros_like(args[2]),
        "d_pgpu": np.zeros_like(args[3]),
        "d_cir": np.zeros_like(args[4]),
        "d_theta_x86": np.zeros_like(args[5]),
        "d_kappa_x86": np.zeros_like(args[6]),
        "d_kappa_arm": np.zeros_like(args[7]),
        "d_w_isa_logits": np.zeros_like(args[8]),
        "d_alpharoof": np.zeros_like(args[9]),
        "d_betasimt": np.zeros_like(args[10]),
        "d_etaboot": np.zeros_like(args[11]),
    }


class _CountingFakeNativeArtifact:
    native_so_path = "fake_native.so"

    def __init__(self, hyperparams=None):
        self.hyperparams = hyperparams
        self.forward_calls = 0
        self.backward_calls = 0

    def forward_callable(self, *args):
        self.forward_calls += 1
        return np.zeros_like(args[0])

    def backward_callable(self, grad, *args):
        self.backward_calls += 1
        return _zero_grad_dict(*args)


def test_099_stage2_emitted_by_stage1_not_raw_generator(monkeypatch) -> None:
    hp = (0.37, 0.31, 0.27, 0.21, 0.31, 0.17, 0.41)
    boot.SelfBootstrappingCompilerEngine._BOOTSTRAPPED_CACHE.pop(hp, None)
    orig_synth = boot.SelfBootstrappingCompilerEngine.synthesize_c99_native_source
    synth_calls = 0

    def counting_synth(*args, **kwargs):
        nonlocal synth_calls
        synth_calls += 1
        return orig_synth(*args, **kwargs)

    monkeypatch.setattr(
        boot.SelfBootstrappingCompilerEngine,
        "synthesize_c99_native_source",
        staticmethod(counting_synth),
    )
    report = boot.SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap(*hp)
    assert synth_calls == 1
    assert report["stage2_emitted_by_stage1"] is True
    assert report["stage2_source_emitter"] in (
        "stage1_native_c_emitter",
        "stage1_ast_bytecode_emitter",
    )
    emitted = report["stage1"].emit_next_stage_source()
    assert hashlib.sha256(emitted.encode("utf-8")).hexdigest() == report["stage2"].source_sha256


def test_099_stage2_fails_when_stage1_lacks_emitter(monkeypatch) -> None:
    hp = (0.38, 0.32, 0.28, 0.22, 0.32, 0.18, 0.42)
    boot.SelfBootstrappingCompilerEngine._BOOTSTRAPPED_CACHE.pop(hp, None)
    orig_compile = boot.SelfBootstrappingCompilerEngine.compile_c99_shared_library

    def no_emitter_compile(c_source, stage_id, build_dir, hyperparams=None):
        art = orig_compile(c_source, stage_id=stage_id, build_dir=build_dir, hyperparams=hyperparams)
        if stage_id == 1:
            art.emit_next_stage_source = None
        return art

    monkeypatch.setattr(
        boot.SelfBootstrappingCompilerEngine,
        "compile_c99_shared_library",
        classmethod(lambda cls, *a, **kw: no_emitter_compile(*a, **kw)),
    )
    with pytest.raises(RuntimeError, match="emitter"):
        boot.SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap(*hp)
    assert hp not in boot.SelfBootstrappingCompilerEngine._BOOTSTRAPPED_CACHE


def test_100_ast_fixed_point_compares_ast_not_c_source_digest() -> None:
    c_src = boot.SelfBootstrappingCompilerEngine.synthesize_c99_native_source()
    digest_orig = boot._extract_c_ssa_ast_sha256(c_src)
    assert digest_orig

    commented = "/* harmless comment */\n\n" + c_src.replace("STAGE_CANONICAL", "OTHER_TAG")
    assert hashlib.sha256(commented.encode("utf-8")).hexdigest() != hashlib.sha256(c_src.encode("utf-8")).hexdigest()
    assert boot._extract_c_ssa_ast_sha256(commented) == digest_orig

    mutated = c_src.replace("double out = y_cpu + bs * w_roof * u_simt + eb * u_boot;",
                            "double out = y_cpu + bs * w_roof * u_simt + 2.0 * eb * u_boot;")
    assert mutated != c_src
    assert boot._extract_c_ssa_ast_sha256(mutated) != digest_orig

    report = boot.SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap()
    assert report["stage1_ast_sha256"]
    assert report["stage1_ast_sha256"] == report["stage2_ast_sha256"]
    assert report["ast_digest_match"] is True


def test_101_bootstrap_verified_checks_fwd_drift_and_rejects_nan() -> None:
    base = {
        "is_native_binary": True,
        "binary_fixed_point_match": True,
        "stage1_to_stage2_fwd_diff": 0.0,
        "stage0_to_stage2_fwd_diff": 0.0,
        "stage1_to_stage2_bwd_diff": 0.0,
        "stage0_to_stage2_bwd_diff": 0.0,
    }
    assert boot._bootstrap_verified(base, require_fwd_diffs=True)

    for bad_key, bad_val in (
        ("stage1_to_stage2_bwd_diff", float("nan")),
        ("stage0_to_stage2_bwd_diff", float("nan")),
        ("stage1_to_stage2_fwd_diff", float("nan")),
        ("stage0_to_stage2_fwd_diff", float("nan")),
        ("stage1_to_stage2_fwd_diff", 1e-6),
        ("stage0_to_stage2_fwd_diff", 1e-6),
        ("stage1_to_stage2_bwd_diff", "bad"),
        ("stage1_to_stage2_bwd_diff", None),
        ("stage1_to_stage2_bwd_diff", True),
    ):
        cand = dict(base)
        cand[bad_key] = bad_val
        assert not boot._bootstrap_verified(cand), f"expected rejection for {bad_key}={bad_val!r}"

    missing_fwd = dict(base)
    missing_fwd.pop("stage1_to_stage2_fwd_diff")
    assert not boot._bootstrap_verified(missing_fwd, require_fwd_diffs=True)


def test_102_unverified_stage2_not_cached_or_used(monkeypatch) -> None:
    hp = (0.39, 0.33, 0.29, 0.23, 0.33, 0.19, 0.43)
    boot.SelfBootstrappingCompilerEngine._BOOTSTRAPPED_CACHE.pop(hp, None)
    orig_compile_ast = boot.SelfBootstrappingCompilerEngine._compile_python_ast_stage_source
    orig_compile_c = boot.SelfBootstrappingCompilerEngine.compile_c99_shared_library

    def tamper_bwd(art):
        orig_bwd = art.backward_callable

        def bad_bwd(*args, **kwargs):
            grads = dict(orig_bwd(*args, **kwargs))
            grads["d_xarm"] = grads["d_xarm"] + 1e-3
            return grads

        art.backward_callable = bad_bwd
        return art

    monkeypatch.setattr(
        boot.SelfBootstrappingCompilerEngine,
        "_compile_python_ast_stage_source",
        classmethod(lambda cls, src, stage_id, hyperparams: (
            tamper_bwd(orig_compile_ast(src, stage_id, hyperparams))
            if stage_id == 2
            else orig_compile_ast(src, stage_id, hyperparams)
        )),
    )
    monkeypatch.setattr(
        boot.SelfBootstrappingCompilerEngine,
        "compile_c99_shared_library",
        classmethod(lambda cls, src, stage_id, build_dir, hyperparams=None: (
            tamper_bwd(orig_compile_c(src, stage_id, build_dir, hyperparams=hyperparams))
            if stage_id == 2
            else orig_compile_c(src, stage_id, build_dir, hyperparams=hyperparams)
        )),
    )
    with pytest.raises(RuntimeError, match="verification failed"):
        boot.SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap(*hp)
    assert hp not in boot.SelfBootstrappingCompilerEngine._BOOTSTRAPPED_CACHE

    # Also verify op.forward() never invokes an unverified artifact if report is tampered post-init.
    monkeypatch.undo()
    cfg = boot.CPUGPUSelfBootstrappingConfig(d_model=8, n_heads=2, num_isa_anchors=2)
    op = boot.CPUGPUSelfBootstrappingOp(cfg)
    fake = _CountingFakeNativeArtifact(hyperparams=op._current_hyperparams())
    op.bootstrap_report["stage2"] = fake
    op.bootstrap_report["stage1_to_stage2_fwd_diff"] = 1.0
    _, diag = op(torch.randn(1, 2, 8))
    assert fake.forward_calls == 0
    assert diag["bootstrap_fixed_point_verified"] == 0.0


def test_103_cpu_native_path_syncs_with_modified_config() -> None:
    torch.manual_seed(103)
    cfg = boot.CPUGPUSelfBootstrappingConfig(d_model=8, n_heads=2, num_isa_anchors=2, gamma_flush=0.35)
    op = boot.CPUGPUSelfBootstrappingOp(cfg)
    x = torch.randn(1, 2, 8)
    fake = _CountingFakeNativeArtifact(hyperparams=op._current_hyperparams())
    op.bootstrap_report["stage2"] = fake
    op.bootstrap_report["is_native_binary"] = True
    op.bootstrap_report["binary_fixed_point_match"] = True
    op(x)
    assert fake.forward_calls == 1

    # Direct autograd guard rejects stale artifact with mismatched hyperparameters.
    shape = (1, 2, 4)
    inputs = [torch.randn(shape) for _ in range(5)]
    params = [torch.randn(4) for _ in range(3)]
    weights = torch.randn(3, 4)
    tails = [torch.randn(4) for _ in range(3)]
    stale = _CountingFakeNativeArtifact(hyperparams=(0.35, 0.30, 0.25, 0.20, 0.30, 0.15, 0.40))
    out_live = boot.FusedCPUGPUSelfBootstrappingFunction.apply(
        *inputs, *params, weights, *tails, 0.85, 0.30, 0.25, 0.20, 0.30, 0.15, 0.40, stale
    )
    out_eager = boot.FusedCPUGPUSelfBootstrappingFunction.apply(
        *inputs, *params, weights, *tails, 0.85, 0.30, 0.25, 0.20, 0.30, 0.15, 0.40, None
    )
    assert stale.forward_calls == 0
    torch.testing.assert_close(out_live, out_eager)

    # Op.forward() re-bootstraps when model.config changes.
    op.config.gamma_flush = 0.85
    out_mod, _ = op(x)
    assert op.bootstrap_report["hyperparams"][0] == 0.85
    ref_cfg = boot.CPUGPUSelfBootstrappingConfig(d_model=8, n_heads=2, num_isa_anchors=2, gamma_flush=0.85)
    ref_op = boot.CPUGPUSelfBootstrappingOp(ref_cfg)
    ref_op.load_state_dict(op.state_dict())
    out_ref, _ = ref_op(x)
    torch.testing.assert_close(out_mod, out_ref)


def test_104_bootstrap_cache_returns_isolated_copies() -> None:
    r1 = boot.SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap()
    r2 = boot.SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap()
    assert r1 is not r2
    assert r1["stage2"] is not r2["stage2"]

    r1["stage1_to_stage2_fwd_diff"] = 999.0
    r1["polluted"] = True
    r1["stage2"].binary_sha256 = "corrupted"
    r3 = boot.SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap()
    assert r2["stage1_to_stage2_fwd_diff"] == 0.0
    assert "polluted" not in r3
    assert r3["stage2"].binary_sha256 != "corrupted"


@pytest.mark.skipif(not torch.cuda.is_available() or not boot.HAS_TRITON, reason="requires CUDA and Triton")
def test_107_roofline_scan_bandwidth_times_scan_phase() -> None:
    cfg = boot.ImplicitFixedPointRooflineConfig(d_model=16, num_pairs=8, max_newton_iters=4)
    block = boot.ImplicitFixedPointRooflineBlock(cfg).cuda()
    res = boot.HardwareRooflineDispatcher.profile_and_select(block, batch=2, seq_len=16, warmup=1, iters=3)
    assert res["triton_scan_ms"] is not None
    assert res["scan_bytes"] > 0
    expected_gb_s = (res["scan_bytes"] / 1e9) / max(res["triton_scan_ms"] / 1e3, 1e-9)
    assert res["effective_scan_gb_s"] == pytest.approx(expected_gb_s, rel=1e-6)


def test_108_explicit_only_arithmetic_intensity_ignores_max_newton_iters() -> None:
    b2 = boot.ImplicitFixedPointRooflineBlock(
        boot.ImplicitFixedPointRooflineConfig(d_model=8, num_pairs=4, max_newton_iters=2, explicit_only=True)
    )
    b20 = boot.ImplicitFixedPointRooflineBlock(
        boot.ImplicitFixedPointRooflineConfig(d_model=8, num_pairs=4, max_newton_iters=20, explicit_only=True)
    )
    bi20 = boot.ImplicitFixedPointRooflineBlock(
        boot.ImplicitFixedPointRooflineConfig(d_model=8, num_pairs=4, max_newton_iters=20, explicit_only=False)
    )
    r2 = boot.HardwareRooflineDispatcher.profile_and_select(b2, batch=1, seq_len=4, warmup=0, iters=1)
    r20 = boot.HardwareRooflineDispatcher.profile_and_select(b20, batch=1, seq_len=4, warmup=0, iters=1)
    ri20 = boot.HardwareRooflineDispatcher.profile_and_select(bi20, batch=1, seq_len=4, warmup=0, iters=1)
    assert r2["effective_solver_iters"] == 1
    assert r20["effective_solver_iters"] == 1
    assert r2["arithmetic_intensity_flop_per_byte"] == r20["arithmetic_intensity_flop_per_byte"]
    assert r2["arithmetic_intensity_flop_per_byte"] < ri20["arithmetic_intensity_flop_per_byte"]


def test_109_profile_and_select_rejects_nonpositive_iters() -> None:
    block = boot.ImplicitFixedPointRooflineBlock(
        boot.ImplicitFixedPointRooflineConfig(d_model=8, num_pairs=4)
    )
    with pytest.raises(ValueError, match="iters"):
        boot.HardwareRooflineDispatcher.profile_and_select(block, batch=1, seq_len=4, warmup=0, iters=0)
    with pytest.raises(ValueError, match="iters"):
        boot.HardwareRooflineDispatcher.profile_and_select(block, batch=1, seq_len=4, warmup=0, iters=-2)
    with pytest.raises(ValueError, match="warmup"):
        boot.HardwareRooflineDispatcher.profile_and_select(block, batch=1, seq_len=4, warmup=-1, iters=1)


def test_114_spin_physics_audit_bind_operator_rebinds_symbols_and_pkg(tmp_path: Path) -> None:
    src_dir = REPO_ROOT / "hybrid_moa_vl_operator_suite" / "spin_chirality"
    iso_dir = tmp_path / "spin_chirality"
    iso_dir.mkdir()
    shutil.copy2(src_dir / "__init__.py", iso_dir / "__init__.py")
    op_copy = (src_dir / "operator.py").read_text(encoding="utf-8")
    op_copy = op_copy.replace(
        "def su2_exp(",
        "def _orig_su2_exp(",
    )
    op_copy += "\ndef su2_exp(omega):\n    return _orig_su2_exp(omega) * 2.0\n"
    (iso_dir / "operator.py").write_text(op_copy, encoding="utf-8")

    probe = (
        f"import sys; sys.path.insert(0, {str(tmp_path)!r}); "
        "import spin_chirality as iso_pkg, spin_chirality.operator as iso_op; "
        f"sys.path.insert(1, {str(REPO_ROOT)!r}); "
        "import tests.physics_checks.spin_chirality.physics_audit as pa; "
        "pa._bind_operator(iso_op, iso_pkg); "
        "assert pa.su2_exp is iso_op.su2_exp; "
        "assert pa._spin_pkg is iso_pkg; "
        "res = pa._check_axis_smoothness(); "
        "assert pa._audit_worst(res) > 0.1, res; "
        "print('CAUGHT')"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=independence._isolated_env(),
    )
    assert proc.returncode == 0, proc.stderr
    assert "CAUGHT" in proc.stdout


def test_115_isolated_env_strips_pythonpath(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "leak_mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert "PYTHONPATH" not in {k.upper() for k in independence._isolated_env()}
    assert "PYTHONPATH" not in {k.upper() for k in smoke_test._isolated_env()}

    proc = subprocess.run(
        [sys.executable, "-B", "-c", "import leak_mod"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=smoke_test._isolated_env(),
    )
    assert proc.returncode != 0


def test_116_review_revision_covers_audit_production_and_physics_checks() -> None:
    full_rev = independence._review_revision()
    audit_only_rev = independence._review_revision(REPO_ROOT / "tests" / "audit")
    assert full_rev != audit_only_rev

    digest = hashlib.sha256()
    targets = (
        REPO_ROOT / "tests" / "audit",
        REPO_ROOT / "tests" / "production_audit",
        REPO_ROOT / "tests" / "physics_checks",
    )
    sources = []
    for target in targets:
        sources.extend(target.rglob("*.py"))
    for source in sorted(set(sources), key=lambda p: p.relative_to(REPO_ROOT).as_posix()):
        digest.update(source.relative_to(REPO_ROOT).as_posix().encode("utf-8") + b"\0")
        digest.update(source.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    assert full_rev == digest.hexdigest()


def test_117_run_review_script_imports_without_pythonpath(tmp_path: Path) -> None:
    script = REPO_ROOT / "tests" / "production_audit" / "run_review.py"
    proc = subprocess.run(
        [sys.executable, "-B", str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=independence._isolated_env(),
    )
    assert proc.returncode == 0, proc.stderr


def test_118_smoke_test_and_gpu_check_have_no_asserts_and_fail_under_O() -> None:
    for rel in ("smoke_test.py", "viz/check_gpu_launch.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert not asserts, f"{rel} still uses assert at lines {asserts}"

    for code in (
        "import smoke_test; smoke_test._require(False, 'forced')",
        "import viz.check_gpu_launch as g; g._require(False, 'forced')",
    ):
        proc = subprocess.run(
            [sys.executable, "-O", "-c", code],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0


def test_119_validate_self_check_result_rejects_magnitude_only_and_invalid() -> None:
    for bad in (
        {"foo_magnitude": 1.0},
        {"skipped_no_torch": 0.0},
        {"err": float("nan")},
        {"err": float("inf")},
        {"err": True},
        {"err": "oops"},
    ):
        with pytest.raises(ValueError):
            smoke_test._validate_self_check_result("probe", bad)

    smoke_test._validate_self_check_result("probe", {"foo_magnitude": 2.0, "err": 0.0})


def test_120_smoke_test_main_clears_global_results() -> None:
    smoke_test.RESULTS.append(("stale_failure", False, "previous run"))
    rc = smoke_test.main(["--quick"])
    assert rc == 0
    assert all(name != "stale_failure" for name, _, _ in smoke_test.RESULTS)


def test_121_gpu_check_rejects_none_param_grad_and_checks_backward_parity() -> None:
    class _PartialMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.used = nn.Parameter(torch.ones(2))
            self.unused = nn.Parameter(torch.ones(2))

        def forward(self, x):
            return x * self.used

    mod = _PartialMod()
    x = torch.ones(2, requires_grad=True)
    out = mod(x)
    out.pow(2).mean().backward()
    assert not gpu_check._finite_output_and_gradients(mod, x, out)

    class _SameFwdDiffBwdFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_in, w_in, scale):
            ctx.scale = scale
            return x_in * w_in

        @staticmethod
        def backward(ctx, grad_out):
            return grad_out * ctx.scale, grad_out * ctx.scale, None

    class _TinyMod(nn.Module):
        def __init__(self, bwd_scale: float):
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
            self.bwd_scale = bwd_scale

        def forward(self, x_in):
            return _SameFwdDiffBwdFn.apply(x_in, self.w, self.bwd_scale)

    m1 = _TinyMod(1.0)
    m2 = _TinyMod(1.5)
    x1 = torch.ones(4, requires_grad=True)
    y1 = m1(x1)
    y1.float().pow(2).mean().backward()
    with pytest.raises(AssertionError, match="梯度不一致"):
        gpu_check._check_cpu_gpu_parity(m1, m2, x1, y1)


def test_122_has_torch_propagates_broken_torch_errors(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    class _FailingFinder:
        def __init__(self, exc):
            self.exc = exc

        def find_spec(self, fullname, path, target=None):
            if fullname == "torch":
                raise self.exc
            return None

    for exc in (OSError("broken libtorch"), ModuleNotFoundError("missing submodule", name="torch._C")):
        finder = _FailingFinder(exc)
        monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
        with pytest.raises(type(exc)):
            smoke_test.has_torch()
        sys.meta_path.remove(finder)

    finder = _FailingFinder(ModuleNotFoundError("No module named 'torch'", name="torch"))
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    assert smoke_test.has_torch() is False


def test_followup_16_bootstrap_native_fallback_warns(monkeypatch, tmp_path) -> None:
    import shutil
    import subprocess
    import warnings

    def _boom(*args, **kwargs):
        raise OSError("forced compiler failure")

    monkeypatch.setattr(subprocess, "run", _boom)
    monkeypatch.setattr(shutil, "which", lambda name: "fake-cc" if name == "gcc" else None)
    py_src = boot.SelfBootstrappingCompilerEngine._synthesize_self_hosting_ast_source(
        0.35, 0.30, 0.25, 0.20, 0.30, 0.15, 0.40
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        art = boot.SelfBootstrappingCompilerEngine.compile_c99_shared_library(
            py_src, stage_id=1, build_dir=str(tmp_path)
        )
    assert art.compiler_used != "fake-cc -O3 -fPIC -shared"
    assert any("falling back to self-hosting Python AST stage" in str(w.message) for w in caught)


def test_followup_18_pyproject_toml_valid() -> None:
    import tomllib

    cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert cfg["project"]["name"] == "neuro-physical-hierarchical-moa-backbone"
    assert cfg["tool"]["setuptools"]["packages"]["find"]["include"] == [
        "hybrid_moa_vl_operator_suite*"
    ]


def test_followup_20_render_film_checks_ffmpeg_and_windows_fonts(monkeypatch) -> None:
    import shutil
    from viz import render_film

    src = (REPO_ROOT / "viz" / "render_film.py").read_text(encoding="utf-8")
    assert "C:/Windows/Fonts/msyh.ttc" in src
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    with pytest.raises(FileNotFoundError, match="ffmpeg"):
        render_film.main()
