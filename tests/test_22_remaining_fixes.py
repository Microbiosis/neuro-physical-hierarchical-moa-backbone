"""Regression tests for the 22 remaining audit fixes."""
from __future__ import annotations

import os
import re
import unittest
import numpy as np


class Test22RemainingFixes(unittest.TestCase):
    def test_16_no_ambiguous_top_level_exports(self) -> None:
        import hybrid_moa_vl_operator_suite as pkg
        pkg._ensure_symbol_index()
        self.assertEqual(pkg._AMBIGUOUS_EXPORTS, {})
        self.assertIsNotNone(pkg.RMSNorm)

    def test_10_non_triton_capability_flags(self) -> None:
        import hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators as wpdu
        import hybrid_moa_vl_operator_suite.nbsc_omega_operator.nbsc_omega_operator as nbsc
        import hybrid_moa_vl_operator_suite.payload as payload
        self.assertFalse(wpdu.SUPPORTS_TRITON)
        self.assertFalse(nbsc.SUPPORTS_TRITON)
        self.assertFalse(payload.SUPPORTS_TRITON)

    def test_14_payload_spatial_cfl_substepping(self) -> None:
        from hybrid_moa_vl_operator_suite.payload import viral_spatial
        w = viral_spatial.initial_world(seed=0)
        # Large dt * transmission > 0.5 triggers CFL substepping without blowup/NaN
        w2 = viral_spatial.step(w, dt=2.0, transmission=1.0, method="euler")
        self.assertTrue(np.all(np.isfinite(w2["payload"])))
        self.assertTrue(np.all(w2["payload"] >= 0.0))

    def test_17_native_bootstrap_with_gcc(self) -> None:
        from hybrid_moa_vl_operator_suite.cpu_gpu_self_bootstrapping_operators import (
            cpu_gpu_self_bootstrapping_operators as mod,
        )
        rep = mod.SelfBootstrappingCompilerEngine.execute_three_stage_self_bootstrap()
        self.assertTrue(rep.get("bootstrap_verified", False))

    def test_22_zero_broken_doc_links(self) -> None:
        broken = []
        for dp, _, fns in sorted(os.walk("docs")):
            for fn in sorted(fns):
                if not fn.endswith(".md"):
                    continue
                fp = os.path.join(dp, fn)
                with open(fp, encoding="utf-8", errors="ignore") as f:
                    txt = f.read()
                for m in re.finditer(r"\]\((\.\./[^)#\s]+)\)", txt):
                    target = os.path.normpath(os.path.join(dp, m.group(1)))
                    if not os.path.exists(target):
                        broken.append((fp, m.group(1)))
        self.assertEqual(broken, [])


if __name__ == "__main__":
    unittest.main()
