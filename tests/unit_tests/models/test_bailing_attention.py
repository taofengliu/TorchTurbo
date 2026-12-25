"""Contracts for Bailing attention adapters shared across model classes."""

import fnmatch
import gc
import os
import random
import sys
import weakref
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import GraphExecGroup, checkpoint

import torchturbo.ops as turbo_ops
from torchturbo.engine.config import ActivationCheckpointingConfig
from torchturbo.models.bailing_hybrid import attention
from torchturbo.models.bailing_hybrid.naive_kda import RMSNormGated


def test_rms_norm_patch_only_changes_supplied_class(monkeypatch):
    calls = []

    def fake_rms_norm(hidden_states, weight, eps):
        calls.append((hidden_states.shape, eps))
        return hidden_states

    monkeypatch.setattr(
        turbo_ops, "ops", SimpleNamespace(rms_norm=fake_rms_norm)
    )

    class TargetNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))
            self.variance_epsilon = 1e-5

        def forward(self, hidden_states):
            return hidden_states

    class OtherNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))
            self.variance_epsilon = 1e-5

        def forward(self, hidden_states):
            return hidden_states

    attention.patch_rms_norm(TargetNorm)
    hidden = torch.randn(2, 4)
    TargetNorm()(hidden)
    OtherNorm()(hidden)

    assert len(calls) == 1
    assert calls[0] == (hidden.shape, 1e-5)


@pytest.mark.parametrize("sp_size", [1, 2])
@pytest.mark.parametrize("no_kda_lora", [True, False])
@pytest.mark.parametrize("cu,expected", [([0, 2, 4], [0, 2, 4]), ([0, 2, 3], [0, 2, 3, 4])])
def test_kda_preserves_packed_boundaries_and_local_parameters(
    monkeypatch, sp_size, no_kda_lora, cu, expected
):
    sp_rank = sp_size - 1
    conv_calls = []
    kda_calls = []

    def conv(**kwargs):
        conv_calls.append(kwargs)
        return kwargs["x"], None

    def chunk_kda(**kwargs):
        kda_calls.append(kwargs)
        # o follows the [B, T, H, Dv] contract; rebuild from flat v.
        return kwargs["v"].unflatten(-1, (kwargs["beta"].shape[-1], -1)), None

    def gated_norm(x, g, weight, bias, activation, **kwargs):
        assert bias is None
        assert activation == "sigmoid"
        return x

    exchanged_streams = []
    waited_streams = []
    waited_events = []
    recorded_events = []
    created_streams = []
    created_events = []

    def gather_sequence(x, seq_dim, head_dim, sp_group, sp_size, a2a_stream=None):
        exchanged_streams.append(a2a_stream)
        full_sequence = torch.cat([x] * sp_size, dim=seq_dim)
        return full_sequence.chunk(sp_size, dim=head_dim)[sp_rank]

    def gather_heads(x, seq_dim, head_dim, sp_group, sp_size, a2a_stream=None):
        exchanged_streams.append(a2a_stream)
        full_heads = torch.cat([x] * sp_size, dim=head_dim)
        return full_heads.chunk(sp_size, dim=seq_dim)[sp_rank]

    monkeypatch.setattr(
        turbo_ops,
        "ops",
        SimpleNamespace(
            causal_conv1d=conv,
            kda=chunk_kda,
        ),
    )
    # Stub the full fla module chain: the patched forward imports
    # ``fla.modules.fused_norm_gate`` at call time, and a real import would
    # drag triton in (unavailable on mac dev hosts).
    for name in ("fla", "fla.modules"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(__path__=[]))
    monkeypatch.setitem(
        sys.modules,
        "fla.modules.fused_norm_gate",
        SimpleNamespace(rms_norm_gated=gated_norm),
    )

    from torchturbo.models.modules.attention.ulysses import ulysses as ulysses_module

    monkeypatch.setattr(ulysses_module, "gather_seq_scatter_heads", gather_sequence)
    monkeypatch.setattr(ulysses_module, "gather_heads_scatter_seq", gather_heads)

    def new_stream(priority=0):
        stream = SimpleNamespace()
        created_streams.append(stream)
        return stream

    def new_event():
        event = SimpleNamespace()
        event.record = lambda stream: recorded_events.append((event, stream))
        created_events.append(event)
        return event

    fake_stream = SimpleNamespace(
        wait_stream=waited_streams.append,
        wait_event=waited_events.append,
    )
    fake_runtime = SimpleNamespace(
        current_stream=lambda: fake_stream,
        new_stream=new_stream,
        new_event=new_event,
    )
    monkeypatch.setattr(attention, "get_device_runtime", lambda: fake_runtime)

    class TargetKDA(nn.Module):
        def forward(self, x):
            return x

    class OtherKDA(nn.Module):
        def forward(self, x):
            return x

    module = TargetKDA()
    module.mode = "chunk"
    module.no_kda_lora = no_kda_lora
    module.num_heads = 2
    module.head_dim = module.head_k_dim = 2

    def projection(out_features):
        return nn.Linear(4, out_features, bias=False)

    module.q_proj = module.k_proj = module.v_proj = projection(4)
    module.f_proj = module.g_proj = projection(4)
    module.f_a_proj = module.g_a_proj = projection(2)
    module.f_b_proj = module.g_b_proj = nn.Linear(2, 4, bias=False)
    module.b_proj = projection(2)
    module.q_conv1d = module.k_conv1d = module.v_conv1d = SimpleNamespace(
        weight=torch.arange(8).reshape(4, 1, 2), bias=None, activation="silu"
    )
    module.A_log = torch.arange(2)
    module.dt_bias = torch.arange(4)
    module.safe_gate = True
    module.lower_bound = -5.0
    module.o_norm = RMSNormGated(2, activation="sigmoid")
    module.o_proj = projection(4)

    attention.patch_kda_forward(TargetKDA, object(), sp_size, sp_rank)
    x = torch.ones(1, 4 // sp_size, 4)
    output, weights, cache = module(
        x, cu_seqlens=torch.tensor(cu, dtype=torch.int32)
    )
    assert weights is cache is None
    assert OtherKDA()(x) is x
    if sp_size > 1:
        (a2a_stream,) = created_streams
        # The gradient exchanges own the remaining events; a forward records
        # only the three QKV gathers.
        q_event, k_event, v_event = created_events[:3]
        # All exchanges share one a2a stream; each convolution waits only
        # on its gather's event, while the chunk and the gated norm wait on
        # the stream covering the trailing gathers and the output scatter.
        assert exchanged_streams == [a2a_stream] * 6
        assert [event for event, _ in recorded_events] == [
            q_event, k_event, v_event,
        ]
        assert [stream for _, stream in recorded_events] == [a2a_stream] * 3
        assert waited_events == [q_event, k_event, v_event]
        assert waited_streams == [a2a_stream, a2a_stream]
    else:
        assert created_streams == []
        assert created_events == []
        assert exchanged_streams == []
        assert waited_streams == []
        assert waited_events == []

    assert len(conv_calls) == 3
    assert len(kda_calls) == 1
    # Convolutions receive full-length metadata (the padded tail becomes a
    # final sequence); recurrent KDA shares the same boundaries.
    for call in conv_calls:
        assert call["packed_params"].cu_seqlens_list == expected
    assert kda_calls[0]["cu_seqlens"] is conv_calls[0]["packed_params"].cu_seqlens
    for call in conv_calls:
        assert call["x"].shape == (1, 4, 4 // sp_size)
        expected_weight = module.q_conv1d.weight.chunk(sp_size, dim=0)[sp_rank]
        torch.testing.assert_close(call["weight"], expected_weight.squeeze(1))
    # Flat [B, T, C] contract: the provider splits heads; SP shards
    # them before the convolution.
    local_heads = 2 // sp_size
    assert kda_calls[0]["q"].shape == (1, 4, local_heads * 2)
    torch.testing.assert_close(
        kda_calls[0]["A_log"], module.A_log.chunk(sp_size)[sp_rank]
    )
    torch.testing.assert_close(
        kda_calls[0]["dt_bias"], module.dt_bias.chunk(sp_size)[sp_rank]
    )


def test_kda_gate_without_lower_bound_matches_softplus():
    from torchturbo.models.bailing_hybrid.naive_kda import naive_kda_lowerbound_gate

    gate = torch.tensor([[[[0.1, -0.2], [0.3, -0.4]]]])
    decay = torch.tensor([0.2, 0.4])
    bias = torch.tensor([0.1, 0.0, -0.1, 0.2])
    expected = -decay.exp()[:, None] * nn.functional.softplus(gate + bias.view(2, 2))
    torch.testing.assert_close(
        naive_kda_lowerbound_gate(gate, decay, bias, None), expected
    )


def _make_vl_kda():
    from torchturbo.models.bailing_moe_v3_vl.modeling_bailing_moe_v3_vl import (
        BailingMoeV3KimiDeltaAttention,
    )

    config = SimpleNamespace(
        hidden_size=32,
        short_conv_kernel_size=4,
        head_dim=16,
        num_attention_heads=2,
        no_kda_lora=True,
        kda_safe_gate=True,
        kda_lower_bound=-5.0,
        rms_norm_eps=1e-6,
    )
    module = BailingMoeV3KimiDeltaAttention(config, layer_idx=0)
    module.eval()
    return module


def test_kda_unpad_resolves_through_patched_module(monkeypatch):
    """KDA unpadding must resolve the engine-patchable module symbol at call time."""
    import transformers.modeling_flash_attention_utils as flash_utils

    from torchturbo.utils.flash_attn_utils import get_unpad_data

    module = _make_vl_kda()
    calls = []

    def counting_unpad(mask):
        calls.append(mask)
        return get_unpad_data(mask)

    monkeypatch.setattr(flash_utils, "_get_unpad_data", counting_unpad)
    hidden = torch.randn(1, 6, 32)
    output, _, _ = module(hidden, attention_mask=torch.ones(1, 6, dtype=torch.long))

    assert output.shape == hidden.shape
    assert len(calls) == 1


def test_kda_unpad_segments_packed_labels_when_patched(monkeypatch):
    """Packed label masks isolate segments once the engine patch is in place."""
    import transformers.modeling_flash_attention_utils as flash_utils

    from torchturbo.utils.flash_attn_utils import get_unpad_data

    module = _make_vl_kda()
    monkeypatch.setattr(flash_utils, "_get_unpad_data", get_unpad_data)

    hidden = torch.randn(1, 5, 32)
    labels = torch.tensor([[1, 1, 2, 2, 0]])
    packed, _, _ = module(hidden, attention_mask=labels)

    segment_a, _, _ = module(hidden[:, :2], attention_mask=None)
    segment_b, _, _ = module(hidden[:, 2:4], attention_mask=None)
    torch.testing.assert_close(packed[:, :2], segment_a)
    torch.testing.assert_close(packed[:, 2:4], segment_b)
    assert torch.count_nonzero(packed[:, 4]) == 0


HEAD_DIM = 2
NUM_HEADS = 2
HIDDEN_SIZE = 4
CU_SEQLENS = (0, 2, 3)


class _TrainableKDA(nn.Module):
    def forward(self, x):
        return x


def _block_exchange(tensor, sp_size, to_gathered):
    """Single-process stand-in for the Ulysses exchange.

    This shard's channel blocks are stacked along the sequence axis. The
    map is a bijection whose inverse is the other direction, so the backward
    exchange is exact and the numeric Jacobian exists.
    """
    batch, sequence, channels, *tail = tensor.shape
    if to_gathered:  # [B, S, sp*C, ...] -> [B, sp*S, C, ...]
        blocks = tensor.reshape(batch, sequence, sp_size, channels // sp_size, *tail)
        return blocks.transpose(1, 2).reshape(
            batch, sp_size * sequence, channels // sp_size, *tail
        )
    # [B, sp*S, C, ...] -> [B, S, sp*C, ...]
    blocks = tensor.reshape(batch, sp_size, sequence // sp_size, channels, *tail)
    return blocks.transpose(1, 2).reshape(
        batch, sequence // sp_size, sp_size * channels, *tail
    )


def _install_overlapped_kda(monkeypatch, log, sp_size=2, plain_ops=False):
    """Install the SP KDA forward with differentiable, logged stand-ins.

    Tests cannot spawn SP ranks, so exchanges become single-process
    bijections. The convolution uses the CPU provider and KDA becomes a pure
    torch function; both log their backward visits, including when they are
    the root of a backward stage. The device runtime records stream and
    event calls into ``log``. With ``plain_ops`` or no log, ordinary PyTorch
    operators avoid retaining extra outputs in the custom logging Function.
    """
    logged_ops = log is not None and not plain_ops

    from torchturbo.models.modules.attention.ulysses import ulysses as ulysses_module
    from torchturbo.ops.providers.native.causal_conv1d import TorchCausalConv1d

    class LoggedOp(torch.autograd.Function):
        """Run ``fn`` on tensor inputs and log each backward visit."""

        @staticmethod
        def forward(ctx, name, fn, *inputs):
            ctx.name, ctx.fn = name, fn
            with torch.enable_grad():
                leaves = [tensor.detach().requires_grad_(True) for tensor in inputs]
                output = fn(*leaves)
            ctx.save_for_backward(output, *leaves)
            return output.detach()

        @staticmethod
        def backward(ctx, grad_output):
            log.append(f"bwd:{ctx.name}")
            output, *leaves = ctx.saved_tensors
            # A recorded graph may be visited by more than one backward call.
            return (
                None,
                None,
                *torch.autograd.grad(
                    output,
                    leaves,
                    grad_output,
                    retain_graph=True,
                    create_graph=torch.is_grad_enabled(),
                ),
            )

    class LoggedLinear(nn.Linear):
        """Linear that runs through ``LoggedOp``, whatever its position in a stage."""

        def __init__(self, name, in_features, out_features):
            super().__init__(in_features, out_features, bias=False, dtype=torch.float64)
            self.op_name = name

        def forward(self, x):
            return LoggedOp.apply(self.op_name, F.linear, x, self.weight)

    def stream_name(stream):
        return "a2a" if stream is not None else "compute"

    def gather_sequence(x, seq_dim, head_dim, sp_group, sp_size, a2a_stream=None, **_):
        if log is not None:
            log.append(f"exch:gather_sequence@{stream_name(a2a_stream)}")
        return _block_exchange(x, sp_size, to_gathered=True)

    def gather_heads(x, seq_dim, head_dim, sp_group, sp_size, a2a_stream=None, **_):
        if log is not None:
            log.append(f"exch:gather_heads@{stream_name(a2a_stream)}")
        return _block_exchange(x, sp_size, to_gathered=False)

    causal_conv1d = TorchCausalConv1d()

    def conv(**kwargs):
        def run(x, weight, bias):
            output, _ = causal_conv1d(
                x,
                weight,
                bias,
                activation=kwargs["activation"],
                initial_state=None,
                output_final_state=False,
                packed_params=kwargs["packed_params"],
            )
            return output

        if not logged_ops:
            return run(kwargs["x"], kwargs["weight"], kwargs["bias"]), None

        # The bias is an input of the logged op, so its gradient path runs.
        return (
            LoggedOp.apply("conv", run, kwargs["x"], kwargs["weight"], kwargs["bias"]),
            None,
        )

    def kda(**kwargs):
        def run(q, k, v, g, beta, A_log, dt_bias):
            q, k, v = (t.unflatten(-1, (-1, HEAD_DIM)) for t in (q, k, v))
            heads = g.shape[-2]
            gate = -A_log.view(heads, 1).exp() * F.softplus(
                g + dt_bias.view(heads, HEAD_DIM)
            )
            return v * torch.sigmoid(q * k + gate) * torch.sigmoid(beta).unsqueeze(-1)

        inputs = (
            kwargs["q"],
            kwargs["k"],
            kwargs["v"],
            kwargs["g"],
            kwargs["beta"],
            kwargs["A_log"],
            kwargs["dt_bias"],
        )
        if not logged_ops:
            return run(*inputs), None
        return LoggedOp.apply("kda", run, *inputs), None

    def gated_norm(x, g, weight, bias, activation, **kwargs):
        assert bias is None and activation == "sigmoid"
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + kwargs["eps"]) * weight * torch.sigmoid(g)

    def new_stream(priority=0):
        return SimpleNamespace(name="a2a")

    event_indices = iter(range(1000))

    def new_event():
        index = next(event_indices)

        def record(stream):
            if log is not None:
                log.append(f"record:event{index}@{stream_name(stream)}")

        return SimpleNamespace(name=f"event{index}", record=record)

    def wait_event(event):
        if log is not None:
            log.append(f"wait:{event.name}")

    def wait_stream(stream):
        if log is not None:
            log.append("wait_stream")

    compute_stream = SimpleNamespace(wait_event=wait_event, wait_stream=wait_stream)
    runtime = SimpleNamespace(
        current_stream=lambda: compute_stream,
        new_stream=new_stream,
        new_event=new_event,
    )

    monkeypatch.setattr(
        turbo_ops, "ops", SimpleNamespace(causal_conv1d=conv, kda=kda)
    )
    for name in ("fla", "fla.modules"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(__path__=[]))
    monkeypatch.setitem(
        sys.modules,
        "fla.modules.fused_norm_gate",
        SimpleNamespace(rms_norm_gated=gated_norm),
    )
    monkeypatch.setattr(ulysses_module, "gather_seq_scatter_heads", gather_sequence)
    monkeypatch.setattr(ulysses_module, "gather_heads_scatter_seq", gather_heads)
    monkeypatch.setattr(attention, "get_device_runtime", lambda: runtime)
    attention.patch_kda_forward(
        _TrainableKDA, object(), sp_size, sp_size - 1
    )
    if logged_ops:
        return LoggedLinear

    def linear(name, in_features, out_features):
        return nn.Linear(
            in_features, out_features, bias=False, dtype=torch.float64
        )

    return linear


class _Conv1d(nn.Module):
    """Depthwise causal convolution whose weight and bias are trainable."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(0.3 * torch.randn(4, 1, 2, dtype=torch.float64))
        self.bias = nn.Parameter(0.3 * torch.randn(4, dtype=torch.float64))
        self.activation = "silu"


def _make_trainable_kda(no_kda_lora, linear):
    """Float64 KDA attention whose every tensor is a trainable parameter."""

    def parameter(*shape):
        return nn.Parameter(0.3 * torch.randn(*shape, dtype=torch.float64))

    module = _TrainableKDA()
    module.mode = "chunk"
    module.no_kda_lora = no_kda_lora
    module.num_heads = NUM_HEADS
    module.head_dim = module.head_k_dim = HEAD_DIM
    module.safe_gate = True
    module.lower_bound = -5.0
    module.q_proj = linear("q_proj", HIDDEN_SIZE, HIDDEN_SIZE)
    module.k_proj = linear("k_proj", HIDDEN_SIZE, HIDDEN_SIZE)
    module.v_proj = linear("v_proj", HIDDEN_SIZE, HIDDEN_SIZE)
    for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
        setattr(module, name, _Conv1d())
    module.A_log = parameter(NUM_HEADS)
    module.dt_bias = parameter(NUM_HEADS * HEAD_DIM)
    if no_kda_lora:
        module.f_proj = linear("f_proj", HIDDEN_SIZE, HIDDEN_SIZE)
        module.g_proj = linear("g_proj", HIDDEN_SIZE, HIDDEN_SIZE)
    else:
        module.f_a_proj = linear("f_a_proj", HIDDEN_SIZE, HEAD_DIM)
        module.f_b_proj = linear("f_b_proj", HEAD_DIM, HIDDEN_SIZE)
        module.g_a_proj = linear("g_a_proj", HIDDEN_SIZE, HEAD_DIM)
        module.g_b_proj = linear("g_b_proj", HEAD_DIM, HIDDEN_SIZE)
    module.b_proj = linear("b_proj", HIDDEN_SIZE, NUM_HEADS)
    module.o_norm = RMSNormGated(HEAD_DIM, activation="sigmoid").double()
    module.o_proj = linear("o_proj", HIDDEN_SIZE, HIDDEN_SIZE)
    return module


def _kda_inputs(module, sp_size=2):
    """Hidden states and the parameters of the module, in registration order.

    The hidden states hold the local share of a packed sequence of four
    tokens, the length the packed boundaries above pad to.
    """
    hidden = torch.randn(
        1, 4 // sp_size, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True
    )
    return hidden, tuple(module.parameters())


def _with_adapter(linear):
    """A projection layer class with a trainable adapter weight next to its own.

    The adapter is a parameter of the projection that the layer does not
    define by itself, standing in for a LoRA weight.
    """

    class AdapterLinear(linear):
        def __init__(self, name, in_features, out_features):
            super().__init__(name, in_features, out_features)
            self.adapter = nn.Parameter(
                0.3 * torch.randn(out_features, in_features, dtype=torch.float64)
            )

        def forward(self, x):
            return super().forward(x) + F.linear(x, self.adapter)

    return AdapterLinear


@pytest.mark.parametrize("sp_size", [1, 2])
@pytest.mark.parametrize("no_kda_lora", [True, False])
@pytest.mark.parametrize("adapter", [False, True])
def test_kda_sp_backward_is_the_adjoint_of_the_forward(
    monkeypatch, sp_size, no_kda_lora, adapter
):
    """The backward is the adjoint of the forward for every parameter of the layer.

    The inputs are the module's parameters themselves, so a parameter that
    the forward uses but a hand-written list could miss, such as an adapter
    weight on a projection, is checked as well. Without sequence parallelism
    the layer runs the same body on its own, without the staged backward.
    """
    linear = _install_overlapped_kda(monkeypatch, [], sp_size)
    # With an adapter, every projection carries the extra weight.
    if adapter:
        linear = _with_adapter(linear)

    torch.manual_seed(0)
    module = _make_trainable_kda(no_kda_lora, linear)
    hidden, parameters = _kda_inputs(module, sp_size)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def layer(hidden_states, *values):
        # gradcheck perturbs the parameters it is given, and these are the
        # ones the module reads.
        return module(hidden_states, cu_seqlens=cu_seqlens)[0]

    # The layer casts beta to float32, so finite differences carry a noise of
    # roughly 1e-7 / eps however small the step; the tolerances stay well below
    # the size of a misplaced or repeated gradient term.
    torch.autograd.gradcheck(layer, (hidden, *parameters), eps=3e-4, atol=5e-4, rtol=1e-3)


def _assert_log_segments(log, segments):
    """The log holds these segments in order; a set segment may interleave."""
    position = 0
    for segment in segments:
        actual = log[position : position + len(segment)]
        assert sorted(actual) == sorted(segment), (segment, actual)
        position += len(segment)
    assert position == len(log)


def _backward_log(log):
    """The log entries of the backward, which starts after the second stream wait."""
    first_wait = log.index("wait_stream")
    return log[log.index("wait_stream", first_wait + 1) + 1 :]


@pytest.mark.parametrize("no_kda_lora", [True, False])
def test_kda_sp_backward_overlaps_grad_exchanges_with_compute(monkeypatch, no_kda_lora):
    """Gradient exchanges launch as soon as their gradient exists.

    Each consumer waits only for its own exchange: the output gate runs
    under the output exchange, the convolutions run under the gate
    exchanges, and each input projection waits for the exchange of its own
    gradient.
    """
    log = []
    linear = _install_overlapped_kda(monkeypatch, log)
    torch.manual_seed(0)
    module = _make_trainable_kda(no_kda_lora, linear)
    hidden, _ = _kda_inputs(module)
    output, _, _ = module(hidden, cu_seqlens=torch.tensor(CU_SEQLENS, dtype=torch.int32))
    output.sum().backward()

    # The forward ends with its second side-stream wait.
    backward = _backward_log(log)
    if no_kda_lora:
        gate_out = ["bwd:g_proj"]
        gate_in = ["bwd:b_proj", "bwd:f_proj"]
    else:
        gate_out = ["bwd:g_b_proj", "bwd:g_a_proj"]
        gate_in = ["bwd:b_proj", "bwd:f_b_proj", "bwd:f_a_proj"]
    # The backward sends one exchange per boundary gradient, in the order
    # output, gate, beta, q, k and v, and records one event behind each.
    sent = [entry for entry in backward if entry.startswith(("exch:", "record:"))]
    # Each exchange, and the event that marks it complete, belongs to the
    # side stream. An exchange on the compute stream serializes with the
    # gradient kernels, and an event recorded there lets the compute stream
    # wait for a signal that the exchange never gives.
    assert [entry.rsplit("@", 1)[1] for entry in sent] == ["a2a"] * 12
    recorded = [
        entry.split(":")[1].split("@")[0]
        for entry in backward
        if entry.startswith("record:")
    ]
    assert len(recorded) == 6
    output_event, gate_event, beta_event, q_event, k_event, v_event = recorded
    assert backward.count("bwd:o_proj") == 1
    _assert_log_segments(
        backward,
        [
            ["bwd:o_proj"],
            ["exch:gather_sequence@a2a", f"record:{output_event}@a2a"],
            gate_out,
            [f"wait:{output_event}"],
            ["bwd:kda"],
            [f"exch:gather_heads@a2a", f"record:{gate_event}@a2a"],
            [f"exch:gather_heads@a2a", f"record:{beta_event}@a2a"],
            ["bwd:conv"] * 3,
            [f"exch:gather_heads@a2a", f"record:{q_event}@a2a"],
            [f"exch:gather_heads@a2a", f"record:{k_event}@a2a"],
            [f"exch:gather_heads@a2a", f"record:{v_event}@a2a"],
            {f"wait:{gate_event}", f"wait:{beta_event}"},
            set(gate_in),
            [f"wait:{q_event}"],
            ["bwd:q_proj"],
            [f"wait:{k_event}"],
            ["bwd:k_proj"],
            [f"wait:{v_event}"],
            ["bwd:v_proj"],
        ],
    )


@pytest.mark.parametrize("use_reentrant", [False, True])
@pytest.mark.parametrize("no_kda_lora", [True, False])
def test_kda_sp_backward_survives_activation_checkpointing(
    monkeypatch, use_reentrant, no_kda_lora
):
    """Recomputing the forward inside backward keeps the same gradients."""
    linear = _install_overlapped_kda(monkeypatch, [])
    torch.manual_seed(0)
    module = _make_trainable_kda(no_kda_lora, linear)
    hidden, parameters = _kda_inputs(module)
    inputs = (hidden, *parameters)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def layer(hidden_states):
        return module(hidden_states, cu_seqlens=cu_seqlens)[0]

    def gradients(output):
        # The reentrant checkpoint rejects torch.autograd.grad with inputs.
        for leaf in inputs:
            leaf.grad = None
        output.sum().backward()
        return [leaf.grad for leaf in inputs]

    expected = gradients(layer(hidden))
    actual = gradients(checkpoint(layer, hidden, use_reentrant=use_reentrant))
    for expected_grad, actual_grad in zip(expected, actual):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("no_kda_lora", [True, False])
def test_kda_sp_backward_skips_frozen_tensors(monkeypatch, no_kda_lora):
    """Frozen tensors get no gradient and leave the hidden gradient unchanged."""
    linear = _install_overlapped_kda(monkeypatch, [])
    torch.manual_seed(0)
    module = _make_trainable_kda(no_kda_lora, linear)
    _, parameters = _kda_inputs(module)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    trainable = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True)
    frozen = trainable.detach().clone().requires_grad_(True)

    module(trainable, cu_seqlens=cu_seqlens)[0].sum().backward()
    for parameter in parameters:
        parameter.requires_grad_(False)
        parameter.grad = None
    module(frozen, cu_seqlens=cu_seqlens)[0].sum().backward()

    torch.testing.assert_close(frozen.grad, trainable.grad)
    assert all(parameter.grad is None for parameter in parameters)


class _LoggedExchange(torch.autograd.Function):
    """The exchange stand-in with its autograd edge, for a plain reference graph."""

    @staticmethod
    def forward(ctx, tensor, sp_size, to_gathered):
        ctx.sp_size = sp_size
        ctx.to_gathered = to_gathered
        return _block_exchange(tensor, sp_size, to_gathered)

    @staticmethod
    def backward(ctx, grad):
        return _block_exchange(grad, ctx.sp_size, not ctx.to_gathered), None, None


class _PlainStages:
    """Stages of one plain autograd graph: exchanges keep their edge and cuts keep the graph."""

    def __init__(self, sp_group=None):
        # Without a process group, an exchange is a single-process stand-in.
        self.sp_group = sp_group

    def exchange(self, name, tensor):
        gather_heads = attention._scatters_sequence(name)
        if self.sp_group is None:
            return _LoggedExchange.apply(tensor, 2, not gather_heads)
        from torchturbo.models.modules.attention.ulysses import ulysses

        exchanges = (ulysses.gather_seq_scatter_heads, ulysses.gather_heads_scatter_seq)
        return exchanges[gather_heads](
            tensor, seq_dim=1, head_dim=2, sp_group=self.sp_group, sp_size=2
        )

    def cut(self, name, tensor):
        return tensor


def _install_plain_kda(monkeypatch, sp_group=None):
    """Let the KDA layer build one plain autograd graph through the same body.

    The body is the one the recorded path stages, and the exchanges keep
    their autograd edge, so the plain graph is what the recorded backward
    has to reproduce. With ``sp_group`` the exchanges are real collectives.
    """

    class Plain:
        @staticmethod
        def apply(attention, run, stages, cu_seqlens, packed_params, hidden, *parameters):
            return run(attention, hidden, cu_seqlens, packed_params, _PlainStages(sp_group))

    monkeypatch.setattr(attention, "_KDASequenceParallel", Plain)


def _gradients(module, hidden_values, hidden_requires_grad):
    """Gradients of one forward-backward: the hidden gradient, then the parameters'."""
    for parameter in module.parameters():
        parameter.grad = None
    hidden = hidden_values.clone().requires_grad_(hidden_requires_grad)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    # The engine runs every backward under such a group.
    with GraphExecGroup():
        module(hidden, cu_seqlens=cu_seqlens)[0].sum().backward()
    return (hidden.grad, *(parameter.grad for parameter in module.parameters()))


def _freeze(module, trainable):
    """Keep a gradient only on the parameters whose name matches a pattern.

    A pattern follows ``fnmatch``; the match is on the full name of a
    parameter.
    """
    for name, parameter in module.named_parameters():
        parameter.requires_grad_(
            any(fnmatch.fnmatch(name, pattern) for pattern in trainable)
        )


def _assert_same_gradients(actual, expected):
    for actual_grad, expected_grad in zip(actual, expected):
        if expected_grad is None:
            assert actual_grad is None
        else:
            torch.testing.assert_close(actual_grad, expected_grad)


def _kda_layer(monkeypatch, no_kda_lora, log=None, adapter=False):
    linear = _install_overlapped_kda(monkeypatch, [] if log is None else log)
    if adapter:
        linear = _with_adapter(linear)
    torch.manual_seed(0)
    return _make_trainable_kda(no_kda_lora, linear)


@pytest.mark.parametrize(
    "enabled,use_reentrant",
    [(True, False), (True, True), (False, False)],
)
def test_kda_sp_backward_matches_engine_activation_checkpointing(
    monkeypatch, enabled, use_reentrant
):
    """Every checkpoint mode of the engine recomputes at most once.

    Each stage of the staged backward is an autograd call of its own. The
    engine runs the backward under the group that lets all of them share one
    recomputation of the checkpointed module, and the gradients stay those
    of the plain graph.
    """
    from torchturbo.engine.backends.fsdp2.backend import (
        FSDP2Backend,
        _ResolvedFSDPPlan,
    )
    from torchturbo.engine.backends.fsdp2.prefetch import FSDPPrefetchManager
    from torchturbo.engine.config import EngineConfig
    from torchturbo.parallel import FSDPPlanSpec

    checkpointing = ActivationCheckpointingConfig(
        enabled=enabled, use_reentrant=use_reentrant
    )
    linear = _install_overlapped_kda(monkeypatch, [], plain_ops=True)
    torch.manual_seed(0)
    module = _make_trainable_kda(False, linear)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = _gradients(module, hidden_values, True)

    num_forward_calls = 0
    original_forward = module.forward

    def counting_forward(*args, **kwargs):
        nonlocal num_forward_calls
        num_forward_calls += 1
        return original_forward(*args, **kwargs)

    module.forward = counting_forward
    num_staged_grad_calls = 0
    original_stage_grad = attention._stage_grad

    def counting_stage_grad(*args, **kwargs):
        nonlocal num_staged_grad_calls
        num_staged_grad_calls += 1
        return original_stage_grad(*args, **kwargs)

    monkeypatch.setattr(attention, "_stage_grad", counting_stage_grad)
    config = EngineConfig(activation_checkpointing=checkpointing)
    backend = SimpleNamespace(
        config=config,
        prefetch_manager=FSDPPrefetchManager(config.backend_config),
    )
    plan = _ResolvedFSDPPlan(
        modules={"": FSDPPlanSpec(activation_checkpoint=True)}, parameters={}
    )
    module = FSDP2Backend._apply_activation_checkpointing(backend, module, plan)

    actual = _gradients(module, hidden_values, True)

    # With checkpointing the module runs once more when the backward
    # recomputes it; no stage of the backward adds a recomputation.
    assert num_forward_calls == 1 + enabled
    assert num_staged_grad_calls > 0
    _assert_same_gradients(actual, expected)


@pytest.mark.parametrize("no_kda_lora", [True, False])
@pytest.mark.parametrize("hidden_requires_grad,trainable", [
    pytest.param(True, {"*"}, id="all-trainable"),
    pytest.param(False, {"*"}, id="hidden-frozen"),
    pytest.param(False, {"o_proj.*", "o_norm.*", "g_*"}, id="output-side-only"),
    pytest.param(True, {"o_proj.*"}, id="hidden-and-output-projection"),
    pytest.param(True, {"A_log", "dt_bias", "q_conv1d.*"}, id="hidden-and-recurrent"),
])
def test_kda_sp_backward_matches_plain_autograd(
    monkeypatch, no_kda_lora, hidden_requires_grad, trainable
):
    """The staged backward reproduces the gradients of one plain autograd graph.

    A partly frozen layer may neither raise nor hand out a gradient to a
    frozen tensor, and its other gradients stay those of the plain graph.
    """
    module = _kda_layer(monkeypatch, no_kda_lora)
    _freeze(module, trainable)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    recorded = _gradients(module, hidden_values, hidden_requires_grad)

    _install_plain_kda(monkeypatch)
    plain = _gradients(module, hidden_values, hidden_requires_grad)
    _assert_same_gradients(recorded, plain)


@pytest.mark.parametrize(
    "trainable",
    [
        pytest.param({"b_proj.weight"}, id="beta-only"),
        pytest.param({"f_a_proj.weight"}, id="gate-first-stage-only"),
        pytest.param({"f_b_proj.weight"}, id="gate-second-stage-only"),
    ],
)
def test_kda_sp_backward_matches_plain_autograd_below_the_gate(monkeypatch, trainable):
    """One trainable gate branch with frozen hidden states reproduces the plain graph.

    The stage sees two roots but receives a gradient for one of them only.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    _freeze(module, trainable)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    recorded = _gradients(module, hidden_values, False)

    _install_plain_kda(monkeypatch)
    plain = _gradients(module, hidden_values, False)
    _assert_same_gradients(recorded, plain)


@pytest.mark.parametrize("hidden_requires_grad", [True, False])
def test_kda_sp_backward_trains_adapter_weights(monkeypatch, hidden_requires_grad):
    """A trainable weight that no projection of the layer defines gets its gradient.

    With LoRA the base weights are frozen and only the adapters train, on a
    layer or on every projection of it. The adapter weight is not listed by
    any name: the recorded path differentiates every parameter of the layer.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False, adapter=True)
    _freeze(module, {"*adapter*"})
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    recorded = _gradients(module, hidden_values, hidden_requires_grad)

    _install_plain_kda(monkeypatch)
    plain = _gradients(module, hidden_values, hidden_requires_grad)
    _assert_same_gradients(recorded, plain)
    names = [name for name, _ in module.named_parameters()]
    for name, gradient in zip(names, recorded[1:]):
        assert (gradient is not None) == ("adapter" in name), name


@pytest.mark.parametrize(
    "trainable,kda_backward,conv_backward,exchanges",
    [
        # Nothing below the output needs a gradient.
        ({"o_proj.weight", "o_norm.weight", "g_*"}, 0, 0, 0),
        # The recurrent step and its output exchange, with nothing below them.
        ({"A_log", "dt_bias"}, 1, 0, 1),
        # One convolution whose gradient stops at its weight.
        ({"q_conv1d.weight"}, 1, 1, 1),
        # One gate branch: its gradient travels back, the others never start.
        ({"b_proj.weight"}, 1, 0, 2),
        # One input projection: the branch is followed down to its exchange.
        ({"q_proj.weight"}, 1, 1, 2),
    ],
)
def test_kda_sp_backward_skips_work_above_frozen_inputs(
    monkeypatch, trainable, kda_backward, conv_backward, exchanges
):
    """A frozen input stops its branch: no backward and no exchange run above it.

    With the hidden states frozen, every exchange of the backward belongs
    to a trainable branch below the recurrent step.
    """
    log = []
    module = _kda_layer(monkeypatch, no_kda_lora=False, log=log)
    _freeze(module, trainable)
    hidden = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    module(hidden, cu_seqlens=cu_seqlens)[0].sum().backward()

    backward = _backward_log(log)
    assert backward.count("bwd:kda") == kda_backward
    assert backward.count("bwd:conv") == conv_backward
    assert sum(entry.startswith("exch:") for entry in backward) == exchanges
    # Every exchange that was sent is waited for before the backward returns.
    assert sum(entry.startswith("wait:") for entry in backward) == exchanges


def test_kda_sp_backward_rejects_second_order_gradients(monkeypatch):
    """The recorded graph is detached from the hidden states, so the backward refuses to build one.

    A backward with ``create_graph=True`` would give wrong or missing
    second-order terms without any error.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    hidden = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True)
    output, _, _ = module(hidden, cu_seqlens=torch.tensor(CU_SEQLENS, dtype=torch.int32))

    with pytest.raises(RuntimeError, match="second-order"):
        torch.autograd.grad(output.sum(), hidden, create_graph=True)


class _NoWeightGradient(torch.autograd.Function):
    """Linear whose backward returns no gradient for its weight."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(weight)
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, grad_output):
        (weight,) = ctx.saved_tensors
        return grad_output @ weight, None


class _NoWeightGradientLinear(nn.Linear):
    def forward(self, x):
        return _NoWeightGradient.apply(x, self.weight)


@pytest.mark.parametrize("change", ["unfreeze-after-forward", "provider-without-weight-gradient"])
def test_kda_sp_backward_keeps_a_tensor_without_a_gradient_at_none(monkeypatch, change):
    """A tensor that the plain graph gives no gradient gets none from the recorded path either.

    A parameter unfrozen after the forward is not part of the forward graph.
    A provider that returns no gradient for a weight leaves the gradients
    of the other tensors as they are.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    silencing = module.o_proj.weight
    if change == "provider-without-weight-gradient":
        module.k_proj = _NoWeightGradientLinear(HIDDEN_SIZE, HIDDEN_SIZE).double()
        silencing = module.k_proj.weight
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)

    unfreeze_after_forward = change == "unfreeze-after-forward"

    def gradients():
        for parameter in module.parameters():
            parameter.grad = None
        if unfreeze_after_forward:
            silencing.requires_grad_(False)
        hidden = hidden_values.clone().requires_grad_(True)
        output, _, _ = module(hidden, cu_seqlens=cu_seqlens)
        if unfreeze_after_forward:
            silencing.requires_grad_(True)
        output.sum().backward()
        return (hidden.grad, *(parameter.grad for parameter in module.parameters()))

    recorded = gradients()

    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        plain = gradients()
    _assert_same_gradients(recorded, plain)
    assert silencing.grad is None


def test_kda_sp_output_without_a_gradient_path_matches_plain(monkeypatch):
    """A layer whose only trainable parameter is unused yields a plain output.

    Neither the hidden states nor any parameter of the computation needs a
    gradient, so the plain path returns an output without a ``grad_fn``. The
    recorded path returns the same, and a trainable operator downstream of
    it still gets its gradient.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    _freeze(module, set())
    module.unused_adapter = nn.Parameter(torch.zeros(2, dtype=torch.float64))
    downstream = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False, dtype=torch.float64)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def gradients():
        for parameter in module.parameters():
            parameter.grad = None
        downstream.zero_grad()
        output, _, _ = module(hidden_values.clone(), cu_seqlens=cu_seqlens)
        assert not output.requires_grad
        downstream(output).sum().backward()
        return (downstream.weight.grad.clone(), module.unused_adapter.grad)

    recorded = gradients()

    _install_plain_kda(monkeypatch)
    plain = gradients()

    torch.testing.assert_close(recorded[0], plain[0])
    assert recorded[1] is None


def test_kda_sp_backward_accumulates_a_weight_shared_by_two_stages(monkeypatch):
    """A weight that two stages use receives the sum of their gradients."""
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    # The same projection serves q and k.
    module.k_proj = module.q_proj
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    recorded = _gradients(module, hidden_values, True)

    _install_plain_kda(monkeypatch)
    plain = _gradients(module, hidden_values, True)
    _assert_same_gradients(recorded, plain)


def test_kda_sp_backward_matches_plain_autograd_on_random_freezes(monkeypatch):
    """Random subsets of trainable tensors and hidden states all reproduce the plain graph."""
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    names = [name for name, _ in module.named_parameters()]
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    choices = random.Random(0)
    num_cases = 0
    for _ in range(40):
        trainable = {name for name in names if choices.random() < 0.4}
        hidden_requires_grad = choices.random() < 0.5
        if not trainable and not hidden_requires_grad:
            continue
        num_cases += 1
        _freeze(module, trainable)
        recorded = _gradients(module, hidden_values, hidden_requires_grad)

        with pytest.MonkeyPatch.context() as plain_patch:
            _install_plain_kda(plain_patch)
            plain = _gradients(module, hidden_values, hidden_requires_grad)
        _assert_same_gradients(recorded, plain)
    assert num_cases == 40


@pytest.mark.parametrize("shared_by_two_stages", [False, True])
def test_kda_sp_backward_runs_a_parameter_hook_once(monkeypatch, shared_by_two_stages):
    """A parameter's ``register_hook`` sees the total gradient exactly once.

    The recorded graph runs the hook of no parameter: the Function
    differentiates stand-ins that share the parameters' data. The hook runs
    when the outer graph accumulates the gradient that the Function returns,
    as in the plain graph, also for a weight that two stages share.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    if shared_by_two_stages:
        # The same projection serves q and k.
        module.k_proj = module.q_proj
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    calls = []

    def hook(grad):
        calls.append(grad.clone())
        return grad * 2

    handle = module.q_proj.weight.register_hook(hook)
    recorded = _gradients(module, hidden_values, True)
    recorded_calls = list(calls)
    del calls[:]

    _install_plain_kda(monkeypatch)
    plain = _gradients(module, hidden_values, True)

    _assert_same_gradients(recorded, plain)
    assert len(recorded_calls) == len(calls) == 1
    torch.testing.assert_close(recorded_calls[0], calls[0])
    handle.remove()


def _live(references):
    gc.collect()
    return sum(reference() is not None for reference in references)


@pytest.mark.parametrize("checkpointed", [False, True])
def test_kda_sp_releases_the_recorded_graph(monkeypatch, checkpointed):
    """The tensors of the recorded graph live until the backward and no longer.

    An input projection root is a gradient edge and never stays alive for the
    backward. Without checkpointing, the other boundary tensors remain live
    until backward. A checkpointed forward frees them with its activations,
    and both paths release them in backward while the output is still
    referenced.
    """

    def track(monkeypatch):
        saved, roots = [], []

        class Tracked(attention._KDAStages):
            # The tensors that enter a boundary; the leaves that leave one
            # share nothing with them but their storage.
            def exchange(self, name, tensor):
                enters = saved if attention._scatters_sequence(name) else roots
                enters.append(weakref.ref(tensor))
                return super().exchange(name, tensor)

            def cut(self, name, tensor):
                saved.append(weakref.ref(tensor))
                return super().cut(name, tensor)

        monkeypatch.setattr(attention, "_KDAStages", Tracked)
        return saved, roots

    saved, roots = track(monkeypatch)
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    hidden = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def layer():
        return module(hidden, cu_seqlens=cu_seqlens)[0]

    output = checkpoint(layer, use_reentrant=False) if checkpointed else layer()
    assert saved and roots
    assert _live(roots) == 0
    assert bool(_live(saved)) == (not checkpointed)
    output.sum().backward()
    assert _live(saved) == 0


def test_kda_sp_without_checkpoint_releases_local_projection_root_lifetime(
    monkeypatch,
):
    """Local projection roots are not retained just to locate their graph nodes."""
    references = {}

    class Tracked(attention._KDAStages):
        def exchange(self, name, tensor):
            references[name] = weakref.ref(tensor)
            return super().exchange(name, tensor)

    monkeypatch.setattr(attention, "_KDAStages", Tracked)
    linear = _install_overlapped_kda(monkeypatch, None)
    torch.manual_seed(0)
    module = _make_trainable_kda(False, linear)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    hidden = hidden_values.clone().requires_grad_(True)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    output = module(hidden, cu_seqlens=cu_seqlens)[0]

    gc.collect()
    for name in ("q", "k", "v", "g", "beta"):
        assert references[name]() is None, name

    output.sum().backward()
    actual = (hidden.grad, *(parameter.grad for parameter in module.parameters()))
    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = _gradients(module, hidden_values, True)
    _assert_same_gradients(actual, expected)


def test_kda_sp_backward_releases_consumed_gradients(monkeypatch):
    """A gradient is free once the stage that consumes it has run.

    The saved boundaries stay alive until the backward returns. The
    gradients computed in between must not join them: each one is handed to
    the side stream or to the stage below, so its memory serves the stages
    still to run.
    """
    leaf_gradients = []
    leaf_ids = set()
    sent_gradients = {}
    alive = {}
    original_stage_grad = attention._stage_grad

    def tracked_stage_grad(roots, grad_outputs, inputs):
        grads = original_stage_grad(roots, grad_outputs, inputs)
        # inputs = (hidden, *leaves, *stand-ins). The leaves are the tensors
        # that cut or exchange created; their gradients are released below.
        for grad, tensor in zip(grads[1:], inputs[1:]):
            if grad is not None and id(tensor) in leaf_ids:
                leaf_gradients.append(weakref.ref(grad))
        return grads

    class Tracked(attention._KDAStages):
        def exchange(self, name, tensor):
            leaf = super().exchange(name, tensor)
            leaf_ids.add(id(leaf))
            return leaf

        def cut(self, name, tensor):
            leaf = super().cut(name, tensor)
            leaf_ids.add(id(leaf))
            return leaf

        def exchange_grad(self, name, grad):
            grad = super().exchange_grad(name, grad)
            if grad is not None:
                sent_gradients[name] = weakref.ref(grad)
            return grad

        def wait_grad(self, name, grad):
            if name == "v":
                # Every stage but the last projection has run. The gradient
                # it waits for is its own, so the others must all be free.
                alive["stages"] = _live(leaf_gradients)
                alive["sent"] = _live(
                    [sent_gradients[name] for name in ("o", "g", "beta", "q", "k")]
                )
            return super().wait_grad(name, grad)

    monkeypatch.setattr(attention, "_stage_grad", tracked_stage_grad)
    monkeypatch.setattr(attention, "_KDAStages", Tracked)
    module = _kda_layer(monkeypatch, no_kda_lora=True)
    hidden, _ = _kda_inputs(module)
    module(hidden, cu_seqlens=torch.tensor(CU_SEQLENS, dtype=torch.int32))[0].sum().backward()

    assert alive == {"stages": 0, "sent": 0}
    assert _live(leaf_gradients) == 0
    assert _live(list(sent_gradients.values())) == 0


def test_kda_sp_output_inplace_change_fails_backward(monkeypatch):
    """The returned output keeps the saved-tensor version check."""
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    hidden, _ = _kda_inputs(module)
    output = module(
        hidden, cu_seqlens=torch.tensor(CU_SEQLENS, dtype=torch.int32)
    )[0]
    output.add_(1)

    with pytest.raises(RuntimeError, match="inplace operation"):
        output.sum().backward()


class _NoDeviceEvents:
    """Device runtime of a process without side streams and events.

    Exchanges run in step with the computation: nothing waits on anything.
    """

    def current_stream(self):
        return self

    def new_stream(self, priority=0):
        # Without a side stream an exchange runs on the stream of its caller.
        return None

    def new_event(self):
        return self

    def record(self, stream):
        return None

    def wait_event(self, event):
        return None

    def wait_stream(self, stream):
        return None


def _gradients_across_real_exchanges(rank, sp_group, recorded):
    """Gradients of one KDA layer whose exchanges are real all-to-all collectives.

    The other tests replace each exchange with a single-process map. Here
    both ranks build the same layer and feed it their own shard of the
    hidden states, so the backward exchanges gradients through gloo. With
    ``recorded`` the layer runs its staged backward; otherwise the exchanges
    stay in one plain autograd graph.
    """
    from torchturbo.models.modules.attention.ulysses import ulysses as ulysses

    with pytest.MonkeyPatch.context() as patch:
        real_exchanges = (
            ulysses.gather_seq_scatter_heads,
            ulysses.gather_heads_scatter_seq,
        )
        linear = _install_overlapped_kda(patch, [], sp_size=2, plain_ops=True)
        patch.setattr(ulysses, "gather_seq_scatter_heads", real_exchanges[0])
        patch.setattr(ulysses, "gather_heads_scatter_seq", real_exchanges[1])
        patch.setattr(
            attention, "get_device_runtime", lambda: _NoDeviceEvents()
        )
        attention.patch_kda_forward(_TrainableKDA, sp_group, 2, rank)
        if not recorded:
            _install_plain_kda(patch, sp_group)
        torch.manual_seed(0)
        module = _make_trainable_kda(True, linear)
        torch.manual_seed(10 + rank)
        hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
        return _gradients(module, hidden_values, True)


def _run_kda_across_ranks(rank, init_file):
    torch.set_num_threads(1)
    os.environ.setdefault(
        "GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo",
    )
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        sp_group = dist.new_group(ranks=[0, 1])
        staged = _gradients_across_real_exchanges(rank, sp_group, recorded=True)
        plain = _gradients_across_real_exchanges(rank, sp_group, recorded=False)
        _assert_same_gradients(staged, plain)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not (dist.is_available() and dist.is_gloo_available()),
    reason="requires torch.distributed with Gloo support",
)
def test_kda_sp_staged_backward_matches_plain_autograd_across_ranks(tmp_path):
    mp.spawn(
        _run_kda_across_ranks,
        args=(str(tmp_path / "kda-exchanges"),),
        nprocs=2,
        join=True,
    )
