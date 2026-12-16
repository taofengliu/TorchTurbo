import sys
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import torchturbo.ops as turbo_ops
from torchturbo.models.bailing_hybrid.attention import patch_kda_forward
from torchturbo.models.bailing_hybrid.modeling_bailing_moe_v3 import (
    BailingMoeV3Config,
    BailingMoeV3KimiDeltaAttention,
)
from torchturbo.models.bailing_hybrid.naive_kda import naive_recurrent_kda


@pytest.mark.parametrize(
    ("use_reentrant", "input_grad"),
    [(None, True), (True, True), (False, True), (None, False)],
)
def test_kda_profile_includes_projections(monkeypatch, use_reentrant, input_grad):
    # Replace only the accelerator kernels so the real projections and
    # their autograd nodes are visible in a CPU trace.
    def kda(q, k, v, g, beta, **kwargs):
        return naive_recurrent_kda(
            q.reshape_as(g), k.reshape_as(g), v.reshape_as(g), g, beta.sigmoid()
        )

    def norm(x, g, weight, *args, **kwargs):
        return x * g.sigmoid() * weight

    monkeypatch.setitem(
        sys.modules, "fla.modules.fused_norm_gate", SimpleNamespace(rms_norm_gated=norm)
    )
    ops = SimpleNamespace(kda=kda, causal_conv1d=lambda x, **kw: (x.sin(), None))
    monkeypatch.setattr(turbo_ops, "ops", ops)

    class Attention(BailingMoeV3KimiDeltaAttention):
        pass

    patch_kda_forward(Attention, None, 1, 0)
    config = BailingMoeV3Config(
        hidden_size=4, num_attention_heads=2, head_dim=2, no_kda_lora=True
    )
    attention = Attention(config, layer_idx=3)
    x = torch.randn(1, 3, 4, requires_grad=input_grad)

    def run(hidden):
        return attention(hidden_states=hidden)[0]

    expected = run(x.cos())
    inputs = [attention.q_proj.weight, attention.o_proj.weight]
    if input_grad:
        inputs.append(x)
    expected_grads = torch.autograd.grad(expected.sum(), inputs)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        hidden = x.cos()
        if use_reentrant is None:
            out = run(hidden)
        else:
            out = checkpoint(run, hidden, use_reentrant=use_reentrant)
        if not input_grad:
            # A partial gradient must not consume the full backward marker.
            (partial_grad,) = torch.autograd.grad(out.sum(), inputs[0], retain_graph=True)
        out.sum().backward()

    if not input_grad:
        torch.testing.assert_close(partial_grad, expected_grads[0])
    torch.testing.assert_close(out, expected)
    for tensor, grad in zip(inputs, expected_grads):
        torch.testing.assert_close(tensor.grad, grad)
    events = prof.events()
    forwards = [e for e in events if e.name == "kda_forward_layer_3"]
    assert len(forwards) == (1 if use_reentrant is None else 2)
    (backward,) = [e for e in events if e.name == "kda_backward_layer_3"]

    def count_inside(scope, name):
        return sum(
            e.name == name
            and scope.time_range.start <= e.time_range.start
            and e.time_range.end <= scope.time_range.end
            for e in events
        )

    # Q, K, V, two gates, beta and output.
    for forward in forwards:
        assert count_inside(forward, "aten::linear") == 7
    assert count_inside(backward, "MmBackward0") == 7
    assert count_inside(backward, "CosBackward0") == 0
