#!/usr/bin/env python3
"""Regression tests for the issues formalized in docs/FORMAL_AUDIT.md."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from hybrid_moa_vl_operator_suite.payload.viral_operator import (  # noqa: E402
    Edge,
    INDEX,
    STATE_COUNT,
    ViralHostOperator,
)
from hybrid_moa_vl_operator_suite.quantum_resource_phasing_operators import (  # noqa: E402
    quantum_resource_phasing_operators as qrp,
)
from hybrid_moa_vl_operator_suite.vacuum_zpe_fluctuation_operators import (  # noqa: E402
    vacuum_zpe_fluctuation_operators as vac,
)


class FormalAuditRegressionTests(unittest.TestCase):
    @unittest.skipUnless(qrp.HAS_TORCH, "PyTorch is required")
    def test_rodrigues_uses_exact_singularity_free_sinc_path(self) -> None:
        # The old truncated Taylor branch differs from exact Rodrigues by less
        # than float64 resolution, so assert the exact path is actually used.
        torch = qrp.torch
        vx = torch.tensor([1.0 / 200.0], dtype=torch.float64)
        zero = torch.zeros_like(vx)
        rx = torch.zeros_like(vx)
        ry = torch.ones_like(vx)
        rz = torch.zeros_like(vx)
        with patch.object(torch, "sinc", wraps=torch.sinc) as sinc:
            ox, oy, oz = qrp._rodrigues_rotate_torch(vx, zero, zero, rx, ry, rz)
        sinc.assert_called()
        norm_sq = ox * ox + oy * oy + oz * oz
        self.assertTrue(torch.allclose(norm_sq, torch.ones_like(norm_sq), atol=1e-15, rtol=0.0))

        # The zero axis must remain a smooth identity, not a division by zero.
        ox0, oy0, oz0 = qrp._rodrigues_rotate_torch(zero, zero, zero, rx, ry, rz)
        self.assertTrue(torch.equal(ox0, rx))
        self.assertTrue(torch.equal(oy0, ry))
        self.assertTrue(torch.equal(oz0, rz))

    @unittest.skipUnless(vac.HAS_TORCH, "PyTorch is required")
    def test_stage_a_stokes_coefficients_are_unit_and_symplectic(self) -> None:
        self.assertTrue(hasattr(vac, "_stokes_unit_coeffs"))
        torch = vac.torch
        sx = torch.tensor([0.0, 1.0, -2.0, 0.25], dtype=torch.float64)
        sy = torch.tensor([0.0, 0.0, 3.0, -0.75], dtype=torch.float64)
        c2, s2 = vac._stokes_unit_coeffs(sx, sy)
        self.assertTrue(torch.isfinite(c2).all())
        self.assertTrue(torch.isfinite(s2).all())
        self.assertTrue(torch.allclose(c2 * c2 + s2 * s2, torch.ones_like(c2), atol=1e-15, rtol=0.0))

        r = torch.tensor(0.7, dtype=torch.float64)
        cr, sr = torch.cosh(r), torch.sinh(r)
        s00 = cr - sr * c2
        s01 = -sr * s2
        s11 = cr + sr * c2
        det = s00 * s11 - s01 * s01
        self.assertTrue(torch.allclose(det, torch.ones_like(det), atol=1e-15, rtol=0.0))

    def test_payload_reports_original_dynamics_residual_after_projection(self) -> None:
        self.assertTrue(hasattr(ViralHostOperator, "last_unprojected_residual"))
        # A constant negative flux makes the projected map G(q)=max(q-1,0)
        # converge at q=0 while the original field remains F(0)=-1.
        op = ViralHostOperator(
            edges=[Edge("constant_drain", None, "payload", 1.0, None, None, -1.0)],
            propagation=0.0,
        )
        state = np.zeros((1, STATE_COUNT), dtype=np.float64)
        state[0, INDEX["payload"]] = 0.2
        new_state, converged = op.forward(state)
        self.assertTrue(converged)
        self.assertEqual(new_state[0, INDEX["payload"]], 0.0)
        self.assertGreater(op.last_unprojected_residual, 0.9)

    def test_payload_reports_zero_residual_at_true_equilibrium(self) -> None:
        self.assertTrue(hasattr(ViralHostOperator, "last_unprojected_residual"))
        op = ViralHostOperator(edges=[], propagation=0.0)
        state = np.zeros((1, STATE_COUNT), dtype=np.float64)
        for name in ("capacity", "tool", "credential"):
            state[0, INDEX[name]] = 1.0
        new_state, converged = op.forward(state)
        self.assertTrue(converged)
        np.testing.assert_allclose(new_state, state, atol=1e-15, rtol=0.0)
        self.assertLess(op.last_unprojected_residual, 1e-15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
