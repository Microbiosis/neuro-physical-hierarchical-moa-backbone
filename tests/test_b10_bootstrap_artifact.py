"""自举第二阶段调用与模型序列化回归。"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid_moa_vl_operator_suite.cpu_gpu_self_bootstrapping_operators import (  # noqa: E402
    cpu_gpu_self_bootstrapping_operators as boot,
)


class _FakeNativeArtifact:
    native_so_path = "fake.so"

    def __init__(self):
        self.forward_calls = 0
        self.backward_calls = 0

    def forward_callable(self, *args):
        self.forward_calls += 1
        return np.zeros_like(args[0])

    def backward_callable(self, grad, *args):
        self.backward_calls += 1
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


def test_issue_045_stage2_artifact_is_used_in_forward_and_backward() -> None:
    artifact = _FakeNativeArtifact()
    shape = (1, 2, 4)
    inputs = [torch.randn(shape, requires_grad=True) for _ in range(5)]
    params = [torch.randn(4, requires_grad=True) for _ in range(3)]
    weights = torch.randn(3, 4, requires_grad=True)
    tails = [torch.randn(4, requires_grad=True) for _ in range(3)]
    out = boot.FusedCPUGPUSelfBootstrappingFunction.apply(
        *inputs,
        *params,
        weights,
        *tails,
        0.35,
        0.30,
        0.25,
        0.20,
        0.30,
        0.15,
        0.40,
        artifact,
    )
    out.sum().backward()
    assert artifact.forward_calls == 1
    assert artifact.backward_calls == 1


def test_issue_046_model_with_generated_functions_is_serializable() -> None:
    config = boot.CPUGPUSelfBootstrappingConfig(
        d_model=8,
        n_heads=2,
        num_isa_anchors=2,
    )
    model = boot.CPUGPUSelfBootstrappingOp(config)
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False)
    assert isinstance(loaded, boot.CPUGPUSelfBootstrappingOp)
    assert "stage2" in loaded.bootstrap_report
