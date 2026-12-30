"""Schrödinger Wave-Particle Duality Unified (WPDU) Operator subpackage."""

from __future__ import annotations

from importlib import import_module

_EXPORT_TO_MODULE = {
    "CompositionalSynergyBlock": "compositional_synergy_operator",
    "CompositionalSynergyConfig": "compositional_synergy_operator",
    "CompositionalSynergyOutput": "compositional_synergy_operator",
    "anneal_mollifier_beta": "compositional_synergy_operator",
    "birkhoff_b3_matrix_np": "compositional_synergy_operator",
    "butterfly_cascade_apply_np": "compositional_synergy_operator",
    "butterfly_cascade_matrix_np": "compositional_synergy_operator",
    "compositional_synergy_stack_np": "compositional_synergy_operator",
    "compositional_synergy_step_np": "compositional_synergy_operator",
    "disarm_antithetic_grad_np": "compositional_synergy_operator",
    "doubly_stochastic_error_np": "compositional_synergy_operator",
    "fast_sigmoid_mollifier_np": "compositional_synergy_operator",
    "kraus_channel_apply_np": "compositional_synergy_operator",
    "krylov_expm_apply_np": "compositional_synergy_operator",
    "lindblad_dephasing_np": "compositional_synergy_operator",
    "low_rank_expm_apply_np": "compositional_synergy_operator",
    "mcwf_single_step_np": "compositional_synergy_operator",
    "stiefel_kraus_operators_np": "compositional_synergy_operator",
    "stinespring_cnot_apply_np": "compositional_synergy_operator",
    "unistochastic_matrix_np": "compositional_synergy_operator",
    "yoshida_4th_order_weights": "compositional_synergy_operator",
    "yoshida_split_step_np": "compositional_synergy_operator",
    "CrossModalSemigroupConfig": "cross_modal_semigroup",
    "CrossModalSemigroupLayer": "cross_modal_semigroup",
    "InfoState": "cross_modal_semigroup",
    "adapt_continuous_field_to_info_state_np": "cross_modal_semigroup",
    "adapt_discrete_event_to_info_state_np": "cross_modal_semigroup",
    "cross_modal_align_loss_np": "cross_modal_semigroup",
    "semigroup_dissipate_np": "cross_modal_semigroup",
    "semigroup_evolve_np": "cross_modal_semigroup",
    "semigroup_mix_np": "cross_modal_semigroup",
    "semigroup_stack_np": "cross_modal_semigroup",
    "semigroup_step_np": "cross_modal_semigroup",
    "HybridInterleavedBlock": "hybrid_interleaved_operator",
    "HybridInterleavedConfig": "hybrid_interleaved_operator",
    "HybridInterleavedOutput": "hybrid_interleaved_operator",
    "block_diag_woodbury_cayley_np": "hybrid_interleaved_operator",
    "causal_born_sparse_kv_np": "hybrid_interleaved_operator",
    "hybrid_interleaved_forward_np": "hybrid_interleaved_operator",
    "per_token_energy_match_np": "hybrid_interleaved_operator",
    "woodbury_cayley_block_apply_np": "hybrid_interleaved_operator",
    "MSADiagnosticConfig": "riemannian_msa_diagnostics",
    "MSADiagnosticResult": "riemannian_msa_diagnostics",
    "PullbackMSADiagnostic": "riemannian_msa_diagnostics",
    "common_subspace_spectral_ratio_np": "riemannian_msa_diagnostics",
    "compare_snn_lnn_geometry_np": "riemannian_msa_diagnostics",
    "graph_input_time_pullback_metric_np": "riemannian_msa_diagnostics",
    "input_time_pullback_metric_np": "riemannian_msa_diagnostics",
    "metric_similarity_analysis_np": "riemannian_msa_diagnostics",
    "numerical_jacobian_np": "riemannian_msa_diagnostics",
    "pullback_metric_from_jacobian_np": "riemannian_msa_diagnostics",
    "pullback_metric_np": "riemannian_msa_diagnostics",
    "snn_bernoulli_fisher_rao_metric_np": "riemannian_msa_diagnostics",
    "snn_fisher_rao_msa_np": "riemannian_msa_diagnostics",
    "spectral_ratio_distance_np": "riemannian_msa_diagnostics",
    "spectral_ratio_similarity_np": "riemannian_msa_diagnostics",
    "HAS_TORCH": "schrodinger_wpdu_operators",
    "BornSpikeCollapseFn": "schrodinger_wpdu_operators",
    "CayleyUnitaryLinear": "schrodinger_wpdu_operators",
    "ComplexFormat": "schrodinger_wpdu_operators",
    "EnergySpikeCollapseFn": "schrodinger_wpdu_operators",
    "MultimodalSchrodingerLayer": "schrodinger_wpdu_operators",
    "MultimodalSchrodingerWorldModel": "schrodinger_wpdu_operators",
    "SchrodingerOutput": "schrodinger_wpdu_operators",
    "SchrodingerWPDUBlock": "schrodinger_wpdu_operators",
    "SchrodingerWPDUConfig": "schrodinger_wpdu_operators",
    "SpatialLayout": "schrodinger_wpdu_operators",
    "UnitarySchrodingerConfig": "schrodinger_wpdu_operators",
    "UnitarySchrodingerOperator": "schrodinger_wpdu_operators",
    "WaveParticleOutput": "schrodinger_wpdu_operators",
    "WorldModelConfig": "schrodinger_wpdu_operators",
    "WorldModelOutput": "schrodinger_wpdu_operators",
    "WPDUBlockOutput": "schrodinger_wpdu_operators",
    "WPDUConfig": "schrodinger_wpdu_operators",
    "WPDUOperator": "schrodinger_wpdu_operators",
    "pack_wave": "schrodinger_wpdu_operators",
    "sinkhorn_doubly_stochastic": "schrodinger_wpdu_operators",
    "split_wave": "schrodinger_wpdu_operators",
    "wave_particle_duality_loss": "schrodinger_wpdu_operators",
    "SNNLNNHybridBlock": "snn_lnn_hybrid_operator",
    "SNNLNNHybridConfig": "snn_lnn_hybrid_operator",
    "SNNLNNHybridOutput": "snn_lnn_hybrid_operator",
    "event_triggered_lnn_step_np": "snn_lnn_hybrid_operator",
    "liquid_attractor_np": "snn_lnn_hybrid_operator",
    "liquid_exact_step_np": "snn_lnn_hybrid_operator",
    "liquid_tau_eff_np": "snn_lnn_hybrid_operator",
    "snn_lnn_coupled_fusion_np": "snn_lnn_hybrid_operator",
    "snn_lnn_hybrid_rollout_np": "snn_lnn_hybrid_operator",
    "snn_lnn_hybrid_stack_np": "snn_lnn_hybrid_operator",
    "snn_membrane_step_np": "snn_lnn_hybrid_operator",
}
_SUBMODULES = set(_EXPORT_TO_MODULE.values())
__all__ = sorted(_EXPORT_TO_MODULE.keys())


def __getattr__(name: str):
    if name in _SUBMODULES:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    mod_name = _EXPORT_TO_MODULE.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(import_module(f".{mod_name}", __name__), name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))

SUPPORTS_TRITON: bool = False
