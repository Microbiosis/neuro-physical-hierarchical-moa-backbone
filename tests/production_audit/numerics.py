"""低精度旋转、变长回退、非连续输入与分片状态探针。"""
import math

import torch

from hybrid_moa_vl_operator_suite.deepspeed_megatron_physics_plugin import deepspeed_megatron_physics_plugin as plug
from hybrid_moa_vl_operator_suite.llm_hierarchy_operators import llm_hierarchy_operators as llm
from hybrid_moa_vl_operator_suite.schrodinger_wpdu_operators import cross_modal_semigroup as cm


def rotation(ev):
    for dtype, autocast in ((torch.float64, False), (torch.float32, False),
                            (torch.float16, False), (torch.bfloat16, False),
                            (torch.float32, True)):
        name = "autocast" if autocast else str(dtype).split(".")[-1]
        model = cm.CrossModalSemigroupLayer(cm.CrossModalSemigroupConfig(
            shared_dim=2, dt=.5, lindblad_gamma=0.)).to(ev.device, dtype=dtype)
        with torch.no_grad():
            for p in (model.skew_a, model.skew_b):
                p.copy_(p.new_tensor([[0., 1.], [-1., 0.]]))
        x = torch.tensor([[1., 0.]], dtype=dtype, device=ev.device, requires_grad=True)
        try:
            with torch.autocast(ev.device, enabled=autocast):
                out = model(x, x)[0]
            out.sum().backward()
        except (RuntimeError, NotImplementedError) as e:
            ev.check("CM-" + name, None, unsupported=str(e).splitlines()[0])
            continue
        y = out.detach().double()
        ref = y.new_tensor([[math.cos(.5), -math.sin(.5)]])
        grad = [x.grad] + [p.grad for p in model.parameters()]
        finite = all(g is not None and bool(torch.isfinite(g).all()) for g in grad)
        err = float((y - ref).abs().max())
        tolerance = 1e-10 if dtype == torch.float64 else (1e-4 if name == "float32" else .01)
        ev.check("CM-" + name, err < tolerance and finite, output=y[0].tolist(),
                 max_error=err, energy=float(y.square().sum()), finite_gradient=finite,
                 tolerance=tolerance, output_dtype=str(out.dtype))


def make_sharded():
    model = plug.HybridPhysicalMoABlock(8, seed=101)
    wrapper = plug.DeepSpeedZeROCompatibleWrapper(model, num_ranks=2, rank=0)
    wrapper.partition_parameters_across_ranks()
    return model, wrapper


def shard_probe(ev):
    if ev.device != "cpu":
        return
    x = torch.randn(2, 7, 8, dtype=torch.double)
    for kind in ("none", "numpy", "torch"):
        model, wrapper = make_sharded()
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        wrapper(x).sum().backward()
        grads = {n: g.clone() for n, g in wrapper.reduce_scatter_gradients().items()}
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            if kind == "numpy":
                wrapper(x.numpy())
            if kind == "torch":
                wrapper(x)
        live = sum(p.grad is not None for p in model.parameters())
        opt.step()
        expected = {n: before[n] - .01 * g for n, g in grads.items()}
        gap = max(float((p.detach() - expected[n]).abs().max()) for n, p in model.named_parameters())
        ev.check("ZERO-read-" + kind, live == len(grads) == 14 and gap < 1e-12,
                 active=live, saved=len(grads), max_update_error=gap)
    model, wrapper = make_sharded()
    restore = plug.HybridPhysicalMoABlock(8, seed=202)
    shard_state = model.state_dict()
    mismatch = [k for k, p in restore.state_dict().items() if p.shape != shard_state[k].shape]
    try:
        restore.load_state_dict(shard_state)
        rejected = False
    except RuntimeError:
        rejected = True
    wrapper.all_gather_parameters()
    restore.load_state_dict(model.state_dict())
    gap = float((restore(x) - model(x)).abs().max().detach())
    ev.check("ZERO-restore", gap < 1e-12, local_shape_mismatches=len(mismatch),
             local_load_rejected=rejected, gathered_output_error=gap)


def attention(ev):
    """实际带掩码与不带掩码前反向对照。保存张量统计只计算注意力模块。"""
    cfg = llm.LLMHierarchyConfig(dim=64, n_heads=4, n_kv_heads=2, ffn_dim=64,
                                 n_layers=1, use_triton=True, flash_min_len=192)
    model = llm.CausalAttentionOp(cfg).to(device=ev.device, dtype=torch.float32).eval()
    for length in (193, 385, 769):
        x = torch.randn(1, 64, length, device=ev.device).transpose(1, 2).requires_grad_()
        dy = torch.randn_like(x)
        outputs, gradients, retained, peaks, graphs = [], [], [], [], []
        for mask in (None, torch.ones(1, length, dtype=torch.bool, device=ev.device)):
            sizes, names = [], set()

            def count(t):
                sizes.append(t.numel() * t.element_size())
                return t

            if ev.device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                initial = torch.cuda.memory_allocated()
            with torch.autograd.graph.saved_tensors_hooks(count, lambda t: t):
                y, _ = model(x, attention_mask=mask)
                seen, stack = set(), [y.grad_fn]
                while stack:
                    v = stack.pop()
                    if v is None or v in seen:
                        continue
                    seen.add(v)
                    names.add(type(v).__name__)
                    stack.extend(parent for parent, _ in v.next_functions)
                dx = torch.autograd.grad(y, x, dy)[0]
            if ev.device == "cuda":
                torch.cuda.synchronize()
                peaks.append(torch.cuda.max_memory_allocated() - initial)
            outputs.append(y.detach().cpu())
            gradients.append(dx.detach().cpu())
            retained.append(sum(sizes))
            graphs.append([n for n in sorted(names) if "Flash" in n or "Softmax" in n])
            del y, dx, seen, _
        err = [float((u - v).abs().max()) for u, v in (outputs, gradients)]
        ev.check("ATTN-" + str(length), all(r < 1e-4 for r in err),
                 error_output_dx=err, saved_tensor_bytes=retained, peak_extra_bytes=peaks, nodes=graphs)


CASES = [rotation, shard_probe, attention]
