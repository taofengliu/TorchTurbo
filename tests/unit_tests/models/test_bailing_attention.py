"""Contracts for Bailing attention adapters shared across model classes."""

import copy
import fnmatch
import functools
import gc
import os
import random
import sys
import weakref
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import (
    GraphExecGroup,
    checkpoint,
    set_checkpoint_early_stop,
)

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
        # The events are created once at install: three QKV gathers and six
        # gradient exchanges. A forward records only the three QKV gathers;
        # creating events per forward would leak and grow this count.
        assert len(created_events) == 9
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


def _install_overlapped_kda(monkeypatch, log, sp_size=2, logged_ops=False):
    """Install the SP KDA forward with differentiable stand-ins.

    Tests cannot spawn SP ranks, so exchanges become single-process
    bijections. The convolution uses the CPU provider and KDA becomes a pure
    torch function. The device runtime records stream and event calls into
    ``log`` when it is a list. With ``logged_ops``, the projections and the
    convolution/KDA operators run through a logging Function that records
    each backward visit, so a test can assert the order of the stages; this
    requires ``log`` to be a list. Otherwise ordinary PyTorch operators run.
    """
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
    # patch_kda_forward rebinds the class forward; register the original so
    # monkeypatch restores it after the test.
    monkeypatch.setattr(_TrainableKDA, "forward", _TrainableKDA.forward)
    attention.patch_kda_forward(
        _TrainableKDA, object(), sp_size, sp_size - 1
    )
    if logged_ops:
        return LoggedLinear

    class Linear(nn.Linear):
        def __init__(self, name, in_features, out_features):
            super().__init__(
                in_features, out_features, bias=False, dtype=torch.float64
            )

    return Linear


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
    linear = _install_overlapped_kda(monkeypatch, None, sp_size)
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
    gradient. Each convolution's input gradient leaves as soon as that
    convolution's backward finishes, while the other convolutions still
    compute.
    """
    log = []
    linear = _install_overlapped_kda(monkeypatch, log, logged_ops=True)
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
            ["bwd:conv", f"exch:gather_heads@a2a", f"record:{q_event}@a2a"],
            ["bwd:conv", f"exch:gather_heads@a2a", f"record:{k_event}@a2a"],
            ["bwd:conv", f"exch:gather_heads@a2a", f"record:{v_event}@a2a"],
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
    linear = _install_overlapped_kda(monkeypatch, None)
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
    linear = _install_overlapped_kda(monkeypatch, None)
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


def _install_plain_kda(monkeypatch):
    """Let the KDA layer build one plain autograd graph through the same body.

    The body is the one the recorded path stages, and the exchanges keep
    their autograd edge, so the plain graph is what the recorded backward
    has to reproduce. The plain stages are the production batch>1 class built
    from the live stages, so the oracle tracks its routing instead of a
    hand-maintained copy. The exchanges are real collectives when the install
    captured them (the multi-rank test) and single-process maps otherwise.
    """
    plain_cls = attention._KDAPlainStages

    class Plain:
        @staticmethod
        def apply(module, run, stages, cu_seqlens, packed_params, hidden, *parameters):
            plain_stages = plain_cls(
                stages.sp_group,
                stages.sp_size,
                stages.a2a_stream,
                stages.qkv_events,
                stages.grad_events,
                stages.gather_sequence,
                stages.gather_heads,
            )
            return run(module, hidden, cu_seqlens, packed_params, plain_stages)

    monkeypatch.setattr(attention, "_KDASequenceParallel", Plain)


def _gradients(module, hidden_values, hidden_requires_grad):
    """Gradients of one forward-backward: the hidden gradient, then the parameters'."""
    for parameter in module.parameters():
        parameter.grad = None
    hidden = hidden_values.clone().requires_grad_(hidden_requires_grad)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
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
    linear = _install_overlapped_kda(monkeypatch, log, logged_ops=log is not None)
    if adapter:
        linear = _with_adapter(linear)
    torch.manual_seed(0)
    return _make_trainable_kda(no_kda_lora, linear)


def _count_forward_calls(module):
    """Wrap the module forward with a counter; the returned list grows per call."""
    calls = []
    original_forward = module.forward

    def counting_forward(*args, **kwargs):
        calls.append(1)
        return original_forward(*args, **kwargs)

    module.forward = counting_forward
    return calls


def _engine_activation_checkpointing(module, enabled, use_reentrant):
    """Wrap the module in activation checkpointing as the FSDP2 backend does."""
    from torchturbo.engine.backends.fsdp2.backend import (
        FSDP2Backend,
        _ResolvedFSDPPlan,
    )
    from torchturbo.engine.backends.fsdp2.prefetch import FSDPPrefetchManager
    from torchturbo.engine.config import EngineConfig
    from torchturbo.parallel import FSDPPlanSpec

    config = EngineConfig(
        activation_checkpointing=ActivationCheckpointingConfig(
            enabled=enabled, use_reentrant=use_reentrant
        )
    )
    backend = SimpleNamespace(
        config=config,
        prefetch_manager=FSDPPrefetchManager(config.backend_config),
    )
    plan = _ResolvedFSDPPlan(
        modules={"": FSDPPlanSpec(activation_checkpoint=True)}, parameters={}
    )
    return FSDP2Backend._apply_activation_checkpointing(backend, module, plan)


@pytest.mark.parametrize(
    "enabled,use_reentrant",
    [(True, False), (True, True), (False, False)],
)
def test_kda_sp_backward_matches_engine_activation_checkpointing(
    monkeypatch, enabled, use_reentrant
):
    """Every checkpoint mode of the engine recomputes at most once.

    Each stage of the staged backward is an autograd call of its own, yet all
    stages share one recomputation of the checkpointed module, and the
    gradients stay those of the plain graph.
    """
    linear = _install_overlapped_kda(monkeypatch, None)
    torch.manual_seed(0)
    module = _make_trainable_kda(False, linear)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = _gradients(module, hidden_values, True)

    forward_calls = _count_forward_calls(module)
    num_staged_grad_calls = 0
    original_stage_grad = attention._stage_grad

    def counting_stage_grad(*args, **kwargs):
        nonlocal num_staged_grad_calls
        num_staged_grad_calls += 1
        return original_stage_grad(*args, **kwargs)

    monkeypatch.setattr(attention, "_stage_grad", counting_stage_grad)
    module = _engine_activation_checkpointing(module, enabled, use_reentrant)

    actual = _gradients(module, hidden_values, True)

    # With checkpointing the module runs once more when the backward
    # recomputes it; no stage of the backward adds a recomputation.
    assert len(forward_calls) == 1 + enabled
    assert num_staged_grad_calls > 0
    _assert_same_gradients(actual, expected)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_kda_sp_backward_outside_a_group_recomputes_the_checkpoint_once(
    monkeypatch, use_reentrant
):
    """A plain ``loss.backward()`` recomputes the checkpoint once.

    No ``GraphExecGroup`` wraps the backward: the stages differentiate the
    recomputed graph, so the checkpoint recomputes once and the gradients
    stay those of the plain graph.
    """
    linear = _install_overlapped_kda(monkeypatch, None)
    torch.manual_seed(0)
    module = _make_trainable_kda(False, linear)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = _gradients(module, hidden_values, True)

    forward_calls = _count_forward_calls(module)
    module = _engine_activation_checkpointing(module, True, use_reentrant)

    for parameter in module.parameters():
        parameter.grad = None
    hidden = hidden_values.clone().requires_grad_(True)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    module(hidden, cu_seqlens=cu_seqlens)[0].sum().backward()
    actual = (hidden.grad, *(parameter.grad for parameter in module.parameters()))

    # The forward runs once and the backward recomputes it once.
    assert len(forward_calls) == 2
    _assert_same_gradients(actual, expected)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_kda_sp_backward_recomputes_a_whole_layer_region_once(
    monkeypatch, use_reentrant, grouped
):
    """A checkpoint region holding the KDA layer and an MLP recomputes once.

    A plain ``loss.backward()`` shares one recomputation between the MLP
    backward and every KDA stage: the stages differentiate the recomputed
    graph, whose saved tensors unpack without touching the region again. An
    explicit ``GraphExecGroup`` around the backward changes nothing. The
    gradients stay those of the plain graph.
    """
    linear = _install_overlapped_kda(monkeypatch, None)
    torch.manual_seed(0)
    module = _make_trainable_kda(False, linear)
    mlp = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False, dtype=torch.float64)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def region(hidden_states):
        return mlp(module(hidden_states, cu_seqlens=cu_seqlens)[0])

    def gradients(output, hidden):
        leaves = (hidden, mlp.weight, *module.parameters())
        for leaf in leaves:
            leaf.grad = None
        if grouped:
            with GraphExecGroup():
                output.sum().backward()
        else:
            output.sum().backward()
        return [leaf.grad for leaf in leaves]

    hidden = hidden_values.clone().requires_grad_(True)
    expected = gradients(region(hidden), hidden)

    forward_calls = _count_forward_calls(module)
    hidden = hidden_values.clone().requires_grad_(True)
    actual = gradients(
        checkpoint(region, hidden, use_reentrant=use_reentrant), hidden
    )

    # The region runs once and the backward recomputes it once, for the MLP
    # and all KDA stages together.
    assert len(forward_calls) == 2
    _assert_same_gradients(actual, expected)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_kda_sp_ac_region_with_two_layers_recomputes_once(
    monkeypatch, use_reentrant, grouped
):
    """A checkpoint region holding two KDA layers recomputes once.

    The one recomputation runs both layers, and each layer's backward reads
    the graph that this recomputation stashed for it. A plain
    ``loss.backward()`` therefore recomputes the region once, with or without
    an explicit ``GraphExecGroup``, and the gradients stay those of the plain
    graph.
    """
    first = _kda_layer(monkeypatch, no_kda_lora=False)
    second = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def region(hidden_states):
        hidden_states = first(hidden_states, cu_seqlens=cu_seqlens)[0]
        return second(hidden_states, cu_seqlens=cu_seqlens)[0]

    def gradients(output, hidden):
        leaves = (hidden, *first.parameters(), *second.parameters())
        for leaf in leaves:
            leaf.grad = None
        if grouped:
            with GraphExecGroup():
                output.sum().backward()
        else:
            output.sum().backward()
        return [leaf.grad for leaf in leaves]

    hidden = hidden_values.clone().requires_grad_(True)
    expected = gradients(region(hidden), hidden)

    forward_calls = (_count_forward_calls(first), _count_forward_calls(second))
    hidden = hidden_values.clone().requires_grad_(True)
    actual = gradients(
        checkpoint(region, hidden, use_reentrant=use_reentrant), hidden
    )

    # Each layer runs once in the forward and once in the recomputation.
    assert [len(calls) for calls in forward_calls] == [2, 2]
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


@pytest.mark.parametrize("requires_grad", [True, False])
@pytest.mark.parametrize("held_as", ["buffer", "attribute", "list", "dict", "closure"])
def test_kda_sp_forward_rejects_a_trainable_non_parameter_used_in_the_forward(
    monkeypatch, requires_grad, held_as
):
    """A trainable tensor the forward reads must be a parameter.

    The staged backward returns gradients only for parameters, so a
    trainable buffer, plain attribute, container element or closure tensor
    that the computation reads would silently receive none; the forward
    walks the recorded graph and rejects it by name. A frozen one is
    ordinary state and passes.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    tensor = torch.ones(1, dtype=torch.float64, requires_grad=requires_grad)
    if held_as == "buffer":
        module.q_proj.register_buffer("scale", tensor)
        read = module.q_proj.scale
        match = r"q_proj\.scale"
    elif held_as == "attribute":
        module.q_proj.scale = tensor
        read = tensor
        match = r"q_proj\.scale"
    elif held_as == "list":
        module.q_proj.scales = [tensor]
        read = module.q_proj.scales[0]
        match = r"q_proj\.scales"
    elif held_as == "dict":
        module.q_proj.scales = {"scale": tensor}
        read = module.q_proj.scales["scale"]
        match = r"q_proj\.scales"
    else:
        # A closure captures the tensor without an attribute to name it.
        read = tensor
        match = "unnamed tensor"
    original = module.q_proj.forward
    module.q_proj.forward = lambda x: original(x) * read
    hidden, _ = _kda_inputs(module)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    if requires_grad:
        with pytest.raises(RuntimeError, match=match):
            module(hidden, cu_seqlens=cu_seqlens)
    else:
        module(hidden, cu_seqlens=cu_seqlens)[0].sum().backward()


@pytest.mark.parametrize("held_as", ["buffer", "attribute"])
def test_kda_sp_forward_passes_an_unused_trainable_tensor(monkeypatch, held_as):
    """A trainable tensor the forward never reads is ordinary state.

    It receives no gradient from either path, so the staged forward must not
    reject it: an EMA or calibration tensor, or one belonging to another
    code path, leaves the layer's parameters training normally.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    tensor = torch.ones(1, dtype=torch.float64, requires_grad=True)
    if held_as == "buffer":
        module.register_buffer("unused_scale", tensor)
    else:
        module.q_proj.unused_scale = tensor
    hidden, _ = _kda_inputs(module)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    module(hidden, cu_seqlens=cu_seqlens)[0].sum().backward()
    assert tensor.grad is None
    assert module.q_proj.weight.grad is not None


def test_kda_sp_backward_replays_under_retain_graph(monkeypatch):
    """The staged backward runs twice on one retained graph, as the plain path.

    Each stage retains its graph, so an outer ``retain_graph=True`` replay
    accumulates the same gradients again. This is the contract that keeps the
    stage activations alive until the backward returns.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def replay_gradients():
        for parameter in module.parameters():
            parameter.grad = None
        hidden = hidden_values.clone().requires_grad_(True)
        output = module(hidden, cu_seqlens=cu_seqlens)[0]
        output.sum().backward(retain_graph=True)
        first = [hidden.grad.clone(), *(p.grad.clone() for p in module.parameters())]
        output.sum().backward()
        second = [hidden.grad, *(p.grad for p in module.parameters())]
        return first, second

    first, second = replay_gradients()
    for before, after in zip(first, second):
        torch.testing.assert_close(after, 2 * before)

    _install_plain_kda(monkeypatch)
    _, plain_second = replay_gradients()
    _assert_same_gradients(second, plain_second)


def test_kda_sp_auxiliary_loss_on_internal_activation_is_unsupported(monkeypatch):
    """An auxiliary loss on a captured internal activation fails (documented).

    The recorded graph is private to the staged backward: the outer auxiliary
    path frees a stage before the Function differentiates it. The plain
    single-graph path supports the same auxiliary loss.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    hidden = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    captured = {}
    module.q_proj.register_forward_hook(
        lambda m, inputs, output: captured.update(act=output)
    )
    output = module(hidden, cu_seqlens=cu_seqlens)[0]
    loss = output.sum() + captured["act"].sum()
    with pytest.raises(RuntimeError, match="second time"):
        loss.backward()

    _install_plain_kda(monkeypatch)
    hidden = hidden.detach().clone().requires_grad_(True)
    output = module(hidden, cu_seqlens=cu_seqlens)[0]
    (output.sum() + captured["act"].sum()).backward()
    assert hidden.grad is not None


def test_stand_in_parameters_restores_after_a_mid_swap_exception():
    """An exception while replacing parameters leaves none replaced."""

    class RaisingParameter(nn.Parameter):
        def detach(self, *args, **kwargs):
            raise RuntimeError("detach failed")

    module = nn.Module()
    module.a = nn.Parameter(torch.ones(2))
    module.b = RaisingParameter(torch.ones(2))
    original_a = module.a
    with pytest.raises(RuntimeError, match="detach failed"):
        with attention._stand_in_parameters(module):
            pass
    assert module.a is original_a
    assert isinstance(module.a, nn.Parameter)


def test_stand_in_parameters_maps_a_frozen_parameter_to_itself():
    """A frozen parameter needs no stand-in leaf and stays in place."""
    module = nn.Module()
    module.trainable = nn.Parameter(torch.ones(2))
    module.frozen = nn.Parameter(torch.ones(2), requires_grad=False)
    trainable, frozen = module.trainable, module.frozen
    with attention._stand_in_parameters(module) as stand_ins:
        assert stand_ins[id(frozen)] is frozen
        assert module.frozen is frozen
        assert module.trainable is stand_ins[id(trainable)]
        assert module.trainable is not trainable
    assert module.trainable is trainable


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
    """The boundary tensors of the recorded graph do not outlive the forward.

    Every exchange root and cut root is a gradient edge, so neither keeps
    its tensor alive for the backward; a cut leaf shares the tensor's
    storage, so the data lives until the backward frees the leaf. Both the
    checkpointed and the plain forward release the boundary tensors right
    away, and the backward releases the leaves while the output is still
    referenced.
    """

    def track(monkeypatch):
        saved, roots = [], []

        class Tracked(attention._KDAStages):
            # Exchange roots and cut roots are gradient edges; neither
            # retains its tensor.
            def exchange(self, name, tensor):
                roots.append(weakref.ref(tensor))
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
    assert _live(saved) == 0
    output.sum().backward()
    assert _live(saved) == 0


def test_kda_sp_without_checkpoint_releases_exchange_root_lifetime(
    monkeypatch,
):
    """Exchange roots are not retained just to locate their graph nodes."""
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
    for name in ("q", "k", "v", "g", "beta", "o"):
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

    def tracked_stage_grad(roots, grad_outputs, inputs, wanted=None, retain_graph=True):
        grads = original_stage_grad(
            roots, grad_outputs, inputs, wanted, retain_graph=retain_graph
        )
        # inputs = (hidden, *stand-ins, *leaves). The leaves are the tensors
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


def test_kda_sp_output_inplace_change_matches_plain(monkeypatch):
    """The caller may modify the returned output in place, as on the plain path.

    The backward roots the output by a gradient edge instead of saving it,
    so an in-place residual fusion on the output keeps the gradients of the
    plain graph.
    """
    linear = _install_overlapped_kda(monkeypatch, None)
    torch.manual_seed(0)
    module = _make_trainable_kda(False, linear)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def gradients():
        for parameter in module.parameters():
            parameter.grad = None
        hidden = hidden_values.clone().requires_grad_(True)
        output, _, _ = module(hidden, cu_seqlens=cu_seqlens)
        output.add_(1)
        output.sum().backward()
        return (hidden.grad, *(parameter.grad for parameter in module.parameters()))

    recorded = gradients()

    _install_plain_kda(monkeypatch)
    plain = gradients()
    _assert_same_gradients(recorded, plain)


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
        linear = _install_overlapped_kda(patch, None, sp_size=2)
        patch.setattr(ulysses, "gather_seq_scatter_heads", real_exchanges[0])
        patch.setattr(ulysses, "gather_heads_scatter_seq", real_exchanges[1])
        patch.setattr(
            attention, "get_device_runtime", lambda: _NoDeviceEvents()
        )
        attention.patch_kda_forward(_TrainableKDA, sp_group, 2, rank)
        if not recorded:
            _install_plain_kda(patch)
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


def _boundary_references(monkeypatch):
    """Weak references to the boundary tensors a staged forward creates.

    Leaves and stand-ins are tracked as tensor objects. A cut source is
    tracked by its storage: the source tensor object may die while a kept
    leaf still pins the data, and only the storage shows that pin.
    """
    refs = {"leaves": [], "stand_ins": [], "cut_storages": []}
    original_stand_ins = attention._stand_in_parameters

    @contextmanager
    def tracked_stand_ins(module):
        with original_stand_ins(module) as mapping:
            refs["stand_ins"].extend(
                weakref.ref(tensor)
                for tensor in mapping.values()
                if tensor.requires_grad
            )
            yield mapping

    class Tracked(attention._KDAStages):
        def exchange(self, name, tensor):
            leaf = super().exchange(name, tensor)
            if self.sp_size > 1 and leaf is not tensor and leaf.requires_grad:
                # The gathered transport result becomes the leaf itself.
                refs["leaves"].append(weakref.ref(leaf))
            return leaf

        def cut(self, name, tensor):
            if self.sp_size > 1 and tensor.requires_grad:
                refs["cut_storages"].append(weakref.ref(tensor.untyped_storage()))
            return super().cut(name, tensor)

    monkeypatch.setattr(attention, "_KDAStages", Tracked)
    monkeypatch.setattr(attention, "_stand_in_parameters", tracked_stand_ins)
    return refs


def _checkpointed_region(module, wrapper, region=None):
    """The region under a raw or backend-style non-reentrant checkpoint."""
    if region is None:
        cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

        def region(x):
            return module(x, cu_seqlens=cu_seqlens)[0]

    if wrapper == "raw":
        return lambda *args: checkpoint(region, *args, use_reentrant=False)
    container = nn.Module()
    container.body = module
    container.forward = region
    return _engine_activation_checkpointing(container, True, False)


@pytest.mark.parametrize("wrapper", ["raw", "backend"])
@pytest.mark.parametrize("num_layers", [1, 2])
def test_kda_sp_ac_forward_releases_the_recorded_graph(
    monkeypatch, wrapper, num_layers
):
    """A checkpointed forward keeps no boundary tensor alive.

    The Function saves only a frozen probe in the original forward of a
    non-reentrant checkpoint and differentiates the recomputed graph, so
    boundary leaves, stand-ins and cut activations are released right after
    the forward, across layers, instead of staying pinned until the output
    graph dies.
    """
    refs = _boundary_references(monkeypatch)
    modules = [
        _kda_layer(monkeypatch, no_kda_lora=False) for _ in range(num_layers)
    ]
    torch.manual_seed(1)
    hidden = torch.randn(
        1, 2, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True
    )
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def region(x):
        for module in modules:
            x = module(x, cu_seqlens=cu_seqlens)[0]
        return x

    forward = _checkpointed_region(modules[0], wrapper, region)
    output = forward(hidden)
    assert refs["leaves"] and refs["stand_ins"] and refs["cut_storages"]
    for name, group in refs.items():
        assert _live(group) == 0, name
    output.sum().backward()
    assert hidden.grad is not None
    for module in modules:
        assert all(p.grad is not None for p in module.parameters())


@pytest.mark.parametrize("wrapper", ["raw", "backend"])
def test_kda_sp_ac_norm_first_layout_releases_attention_input(monkeypatch, wrapper):
    """A norm before the layer keeps no activation pinned either.

    The shipped decoder layout runs ``input_layernorm`` before attention
    inside one checkpoint region. The probe is frozen, so it pins neither
    the norm output storage nor anything below it; a trainable probe would
    keep one ``[B, T/sp, H]`` activation per layer alive through its
    gradient accumulator.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    norm = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False, dtype=torch.float64)
    torch.manual_seed(1)
    hidden = torch.randn(
        1, 2, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True
    )
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    storages = []

    def region(x):
        attention_input = norm(x)
        storages.append(weakref.ref(attention_input.untyped_storage()))
        return module(attention_input, cu_seqlens=cu_seqlens)[0]

    forward = _checkpointed_region(module, wrapper, region)
    output = forward(hidden)
    assert len(storages) == 1
    assert _live(storages) == 0
    output.sum().backward()
    assert hidden.grad is not None and norm.weight.grad is not None


@pytest.mark.parametrize("wrapper", ["raw", "backend"])
@pytest.mark.parametrize("early_stop", [True, False])
@pytest.mark.parametrize("layout", ["kda_mlp", "two_kda", "norm_kda_mlp"])
def test_kda_sp_ac_region_shapes_match_plain(monkeypatch, wrapper, early_stop, layout):
    """Every region shape recomputes once and keeps the plain gradients.

    The original forward and the recompute save the same probe list, so the
    holder slots of the ops around the layer stay aligned: an MLP after the
    layer, a second KDA layer, or a norm before it, with early stop on or
    off.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    mlp = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False, dtype=torch.float64)
    norm = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False, dtype=torch.float64)
    second = _kda_layer(monkeypatch, no_kda_lora=False) if layout == "two_kda" else None
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def region(x):
        if layout == "kda_mlp":
            return mlp(module(x, cu_seqlens=cu_seqlens)[0])
        if layout == "norm_kda_mlp":
            return mlp(module(norm(x), cu_seqlens=cu_seqlens)[0])
        h = module(x, cu_seqlens=cu_seqlens)[0]
        return second(h, cu_seqlens=cu_seqlens)[0]

    extra_modules = [norm, mlp] + ([second] if second is not None else [])

    def gradients(forward):
        hidden = hidden_values.clone().requires_grad_(True)
        for leaf in (norm.weight, mlp.weight):
            leaf.grad = None
        for owner in (module, second):
            if owner is not None:
                for parameter in owner.parameters():
                    parameter.grad = None
        output = forward(hidden)
        output.sum().backward()
        return (
            hidden.grad,
            *(p.grad for p in module.parameters()),
            *(p.grad for owner in extra_modules for p in owner.parameters()),
        )

    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = gradients(region)

    with set_checkpoint_early_stop(early_stop):
        forward = _checkpointed_region(module, wrapper, region)
        actual = gradients(forward)
    _assert_same_gradients(actual, expected)


@pytest.mark.parametrize("wrapper", ["raw", "backend"])
def test_kda_sp_ac_frozen_hidden_matches_plain(monkeypatch, wrapper):
    """A frozen layer input still recomputes through the frozen probe."""
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def region(x):
        return module(x, cu_seqlens=cu_seqlens)[0]

    def gradients(forward):
        for parameter in module.parameters():
            parameter.grad = None
        output = forward(hidden_values.clone())
        output.sum().backward()
        return (None, *(p.grad for p in module.parameters()))

    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = gradients(region)

    forward = _checkpointed_region(module, wrapper, region)
    actual = gradients(forward)
    _assert_same_gradients(actual, expected)


@pytest.mark.parametrize("same_input", [False, True])
def test_kda_sp_ac_reused_module_raises(monkeypatch, same_input):
    """One module called twice in a region raises, whatever the inputs.

    The stash holds one recomputed graph per module. The recomputation runs
    both calls and leaves the second call's graph in the stash; the backward
    that consumes it clears the stash, so the other backward finds none. On
    different inputs the surviving stash also fails the data pointer check.
    Either way the guard raises instead of silently differentiating a graph
    that belongs to another call.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    x = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True)
    y = x if same_input else torch.randn(
        1, 2, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True
    )
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def region(a, b):
        return (
            module(a, cu_seqlens=cu_seqlens)[0]
            + module(b, cu_seqlens=cu_seqlens)[0]
        )

    output = checkpoint(region, x, y, use_reentrant=False)
    with pytest.raises(RuntimeError, match="stale"):
        output.sum().backward()


def test_kda_sp_ac_reused_module_inplace_input_raises(monkeypatch):
    """An in-place rewrite of the shared input between two calls raises.

    The two calls' probe and stashed leaf share storage, so data_ptr alone
    matches and the old guard passed. The version captured at each forward
    differs once the input is rewritten in place, so the guard rejects the
    stale stash instead of silently differentiating the wrong call's graph.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    x = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def region(x):
        # A non-leaf input, so an in-place rewrite bumps its version counter.
        h = x * 1
        first = module(h, cu_seqlens=cu_seqlens)[0]
        h.mul_(2)
        module(h, cu_seqlens=cu_seqlens)[0]  # overwrites the stash
        return first

    output = checkpoint(region, x, use_reentrant=False)
    with pytest.raises(RuntimeError, match="stale"):
        output.sum().backward()


@pytest.mark.parametrize("wrapper", ["raw", "backend"])
@pytest.mark.parametrize("early_stop", [True, False])
def test_kda_sp_ac_probe_recomputes_the_region_once(monkeypatch, wrapper, early_stop):
    """Unpacking the frozen probe recomputes the region exactly once."""
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden = torch.randn(
        1, 2, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True
    )
    forward_calls = _count_forward_calls(module)
    forward = _checkpointed_region(module, wrapper)
    with set_checkpoint_early_stop(early_stop):
        output = forward(hidden)
        assert len(forward_calls) == 1
        output.sum().backward()
    assert len(forward_calls) == 2
    assert hidden.grad is not None


@pytest.mark.parametrize("hook_kind", ["partial", "callable", "bound", "fake-closure"])
def test_kda_sp_ac_user_pack_hook_degrades_to_saved_leaves(monkeypatch, hook_kind):
    """A user pack hook the phase detection cannot inspect keeps HEAD behavior.

    A hook pushed inside the checkpoint region sits on top of the
    checkpoint's own pack. Non-function hooks have no closure protocol to
    read; the detection must return None instead of raising, and the
    Function then saves its leaves as without checkpointing: pinned, but
    with the plain gradients.
    """

    def identity(tensor):
        return tensor

    class CallableHook:
        def __call__(self, tensor):
            return tensor

    class BoundHook:
        def pack(self, tensor):
            return tensor

    class FakeClosureHook:
        # Entries are not closure cells; reading cell_contents would raise.
        __closure__ = (object(),)

        def __call__(self, tensor):
            return tensor

    hooks = {
        "partial": functools.partial(identity),
        "callable": CallableHook(),
        "bound": BoundHook().pack,
        "fake-closure": FakeClosureHook(),
    }
    pack = hooks[hook_kind]

    refs = _boundary_references(monkeypatch)
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def region(x):
        with torch.autograd.graph.saved_tensors_hooks(pack, identity):
            return module(x, cu_seqlens=cu_seqlens)[0]

    def gradients(forward):
        for parameter in module.parameters():
            parameter.grad = None
        hidden = hidden_values.clone().requires_grad_(True)
        output = forward(hidden)
        output.sum().backward()
        return (hidden.grad, *(p.grad for p in module.parameters()))

    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = gradients(region)

    output_holder = []

    def tracked_region(x):
        output = region(x)
        output_holder.append(output)
        return output

    forward = _checkpointed_region(module, "raw", tracked_region)
    actual = gradients(forward)
    _assert_same_gradients(actual, expected)
    # The degraded path saves the leaves, so the original forward's boundary
    # leaves stay pinned until the output graph is released (HEAD behavior).
    assert _live(refs["leaves"]) > 0
    del output_holder
    gc.collect()


def test_kda_sp_ac_pruned_backward_leaves_a_bounded_stash(monkeypatch):
    """A backward that skips the layer leaves one stale stash until the next forward.

    The recompute writes the stash even when the pruned backward never
    consumes it. While it holds gradient edges the module cannot be
    deep-copied; the next checkpointed forward clears it. A layer whose
    every tensor is frozen stashes only None roots and copies fine.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    mlp = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, bias=False, dtype=torch.float64)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def region(x):
        return mlp(module(x, cu_seqlens=cu_seqlens)[0])

    forward = _checkpointed_region(module, "raw", region)
    hidden = hidden_values.clone().requires_grad_(True)
    output = forward(hidden)
    # Only the MLP weight is wanted: the KDA Function backward never runs.
    (mlp_grad,) = torch.autograd.grad(output.sum(), mlp.weight)
    assert mlp_grad is not None
    with pytest.raises(TypeError, match="pickle"):
        copy.deepcopy(module)
    assert set(module.state_dict()) == {
        name for name, _ in module.named_parameters()
    } | {name for name, _ in module.named_buffers()}

    # A consistently pruned step rewrites the stash: the window is bounded
    # to one stale stash at a time, not to a single step.
    hidden = hidden_values.clone().requires_grad_(True)
    output = forward(hidden)
    torch.autograd.grad(output.sum(), mlp.weight)
    with pytest.raises(TypeError, match="pickle"):
        copy.deepcopy(module)

    # The next checkpointed forward clears the stale stash.
    forward(hidden_values.clone().requires_grad_(True))
    copy.deepcopy(module)

    # A fully frozen layer stashes None roots only and stays copyable.
    _freeze(module, set())
    hidden = hidden_values.clone()
    output = forward(hidden)
    output.sum().backward()
    copy.deepcopy(module)


def test_kda_sp_without_ac_backward_out_of_order_ignores_the_stash(monkeypatch):
    """Without checkpointing the backward uses its own ctx, never the stash.

    Two forwards before two backwards in reverse order each differentiate
    their own saved graph, even with a stale AC stash left on the module.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    sentinel = {"sentinel": True}
    module._kda_stash = sentinel

    def gradients(forward):
        for parameter in module.parameters():
            parameter.grad = None
        first = hidden_values.clone().requires_grad_(True)
        second = (hidden_values * 2).clone().requires_grad_(True)
        out1 = forward(first)
        out2 = forward(second)
        out2.sum().backward(retain_graph=True)
        out1.sum().backward()
        return (
            first.grad,
            second.grad,
            *(p.grad for p in module.parameters()),
        )

    def plain_region(x):
        return module(x, cu_seqlens=cu_seqlens)[0]

    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = gradients(plain_region)
    actual = gradients(plain_region)
    _assert_same_gradients(actual, expected)
    assert module._kda_stash is sentinel


@pytest.mark.parametrize("wrapper", ["raw", "backend"])
def test_kda_sp_ac_replays_under_retain_graph(monkeypatch, wrapper):
    """A retain_graph replay works: every backward call recomputes again.

    Each backward call gets its own recomputation of the region; the
    backend's recompute context must allow re-entry for that. Three
    consecutive replays accumulate the same gradients three times.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)

    def run(forward):
        for parameter in module.parameters():
            parameter.grad = None
        hidden = hidden_values.clone().requires_grad_(True)
        output = forward(hidden)
        for _ in range(2):
            output.sum().backward(retain_graph=True)
        output.sum().backward()
        return (hidden.grad, *(p.grad for p in module.parameters()))

    def plain_region(x):
        cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
        return module(x, cu_seqlens=cu_seqlens)[0]

    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = run(plain_region)
    forward = _checkpointed_region(module, wrapper)
    actual = run(forward)
    _assert_same_gradients(actual, expected)


def test_kda_sp_forward_memoizes_the_trainable_leaf_check(monkeypatch):
    """The graph walk runs once per trainable-state fingerprint.

    The check validates a static structural property; a steady training
    loop must not walk the whole graph on every forward (and every
    recompute). Freezing a parameter, flipping the hidden input's gradient
    flag or switching the LoRA branch re-runs it.
    """
    calls = []
    original = attention._graph_trainable_leaves

    def counting(roots):
        calls.append(1)
        return original(roots)

    monkeypatch.setattr(attention, "_graph_trainable_leaves", counting)
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)

    def forward(requires_grad):
        hidden = hidden_values.clone().requires_grad_(requires_grad)
        return module(hidden, cu_seqlens=cu_seqlens)[0]

    forward(True).sum().backward()
    assert len(calls) == 1
    forward(True).sum().backward()
    assert len(calls) == 1
    module.q_proj.weight.requires_grad_(False)
    forward(True).sum().backward()
    assert len(calls) == 2
    forward(False).sum().backward()
    assert len(calls) == 3
    module.no_kda_lora = True
    linear = type(module.f_a_proj)
    module.f_proj = linear("f_proj", HIDDEN_SIZE, HIDDEN_SIZE)
    module.g_proj = linear("g_proj", HIDDEN_SIZE, HIDDEN_SIZE)
    forward(False).sum().backward()
    assert len(calls) == 4

    # Under a non-reentrant checkpoint the original forward and its
    # recompute share the fingerprint, so one walk serves both.
    before = len(calls)
    checkpointed = _checkpointed_region(module, "raw")
    output = checkpointed(hidden_values.clone().requires_grad_(True))
    output.sum().backward()
    assert len(calls) == before + 1


@pytest.mark.parametrize(
    "tap,mode",
    [
        ("hidden-leaf", "plain"),
        ("hidden-leaf", "retain"),
        ("hidden-leaf", "pruned"),
        ("internal", "retain"),
        ("internal", "pruned"),
    ],
)
def test_kda_sp_auxiliary_loss_silent_modes_match_no_aux(monkeypatch, tap, mode):
    """The unsupported auxiliary patterns that do not raise drop silently.

    A tap on a leaf the staged backward discards (the hidden leaf) never
    raises; an internal tap raises only when a plain backward frees the
    stage, not under retain_graph or an inputs-pruned autograd.grad. Every
    silent mode returns exactly the gradients of the loss without the
    auxiliary term -- the auxiliary contribution is lost, not merged.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    captured = {}
    if tap == "hidden-leaf":
        module.q_proj.register_forward_pre_hook(
            lambda m, args: captured.update(act=args[0])
        )
    else:
        module.q_proj.register_forward_hook(
            lambda m, args, output: captured.update(act=output)
        )

    def gradients(with_aux):
        for parameter in module.parameters():
            parameter.grad = None
        hidden = hidden_values.clone().requires_grad_(True)
        output = module(hidden, cu_seqlens=cu_seqlens)[0]
        loss = output.sum()
        if with_aux:
            loss = loss + 0.5 * captured["act"].sum()
        if mode == "plain":
            loss.backward()
        elif mode == "retain":
            loss.backward(retain_graph=True)
        else:
            grads = torch.autograd.grad(
                loss, [hidden, *module.parameters()], allow_unused=True
            )
            for leaf, grad in zip((hidden, *module.parameters()), grads):
                leaf.grad = grad
        return (hidden.grad, *(p.grad for p in module.parameters()))

    without_aux = gradients(False)
    with_aux = gradients(True)
    for actual, expected in zip(with_aux, without_aux):
        if expected is None:
            assert actual is None
        else:
            assert torch.equal(actual, expected)


def test_kda_sp_forward_rejects_sub_projection_fsdp_units(tmp_path, monkeypatch):
    """A sub-projection FSDP unit fails with actionable guidance.

    The unit's pre-forward hook restores its real parameters after the
    stand-in swap, so the graph reaches tensors the staged backward cannot
    return gradients for. The error must point at the FSDP granularity,
    not just name an unsharded tensor.
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    if not dist.is_gloo_available():
        pytest.skip("requires Gloo")
    os.environ.setdefault(
        "GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo",
    )
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1,
    )
    try:
        mesh = init_device_mesh("cpu", (1,))
        module = _kda_layer(monkeypatch, no_kda_lora=False)
        fully_shard(module.q_proj, mesh=mesh)
        fully_shard(module, mesh=mesh)
        hidden = torch.randn(
            1, 2, HIDDEN_SIZE, dtype=torch.float64, requires_grad=True
        )
        cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
        with pytest.raises(RuntimeError, match="FSDP"):
            module(hidden, cu_seqlens=cu_seqlens)
    finally:
        dist.destroy_process_group()


def test_kda_sp_attention_level_fsdp_unit_trains(tmp_path, monkeypatch):
    """An attention-level FSDP unit trains through the staged backward.

    The docstring declares this granularity legal (a unit on a sub-projection
    is rejected). With the unit at the attention layer, the stand-in swap and
    the staged backward must produce the plain gradients, both directly and
    under activation checkpointing.
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    if not dist.is_gloo_available():
        pytest.skip("requires Gloo")
    os.environ.setdefault(
        "GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo",
    )
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1,
    )
    try:
        mesh = init_device_mesh("cpu", (1,))
        module = _kda_layer(monkeypatch, no_kda_lora=False)
        torch.manual_seed(1)
        hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
        cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

        def region(x):
            return module(x, cu_seqlens=cu_seqlens)[0]

        def gradients(forward):
            for parameter in module.parameters():
                parameter.grad = None
            hidden = hidden_values.clone().requires_grad_(True)
            output = forward(hidden)
            output.sum().backward()
            return (
                hidden.grad,
                *(
                    p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
                    for p in module.parameters()
                ),
            )

        with pytest.MonkeyPatch.context() as plain_patch:
            _install_plain_kda(plain_patch)
            expected = gradients(region)

        fully_shard(module, mesh=mesh)
        _assert_same_gradients(gradients(region), expected)

        ac_forward = _engine_activation_checkpointing(module, True, False)

        def wrapped(x):
            return ac_forward(x, cu_seqlens=cu_seqlens)[0]

        _assert_same_gradients(gradients(wrapped), expected)
    finally:
        dist.destroy_process_group()


def test_kda_sp_backend_reentrant_ac_frozen_hidden_trains(monkeypatch):
    """The backend's reentrant wrapper anchors a frozen input to backward.

    A raw reentrant checkpoint with no gradient-bearing input raises; the
    backend supplies a scalar grad anchor, so a frozen layer input still
    trains the parameters.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    def region(x):
        return module(x, cu_seqlens=cu_seqlens)[0]

    def gradients(forward):
        for parameter in module.parameters():
            parameter.grad = None
        output = forward(hidden_values.clone())
        output.sum().backward()
        return (None, *(p.grad for p in module.parameters()))

    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = gradients(region)
    forward = _engine_activation_checkpointing(module, True, True)

    def wrapped(x):
        return forward(x, cu_seqlens=cu_seqlens)[0]

    actual = gradients(wrapped)
    _assert_same_gradients(actual, expected)


@pytest.mark.parametrize("interleaved", [False, True])
def test_kda_sp_ac_gradient_accumulation_matches_plain(monkeypatch, interleaved):
    """Two microbatches accumulate the plain gradients.

    Whether the forwards interleave with the backwards or both run first,
    the recomputed stashes serve each backward its own graph.
    """
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden_values = [
        torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64) for _ in range(2)
    ]
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    checkpointed = _checkpointed_region(module, "backend")

    def run(forward):
        for parameter in module.parameters():
            parameter.grad = None
        hiddens = [values.clone().requires_grad_(True) for values in hidden_values]
        if interleaved:
            for hidden in hiddens:
                forward(hidden).sum().backward()
        else:
            outputs = [forward(hidden) for hidden in hiddens]
            for output in outputs:
                output.sum().backward()
        return (
            *(hidden.grad for hidden in hiddens),
            *(p.grad for p in module.parameters()),
        )

    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = run(lambda x: module(x, cu_seqlens=cu_seqlens)[0])
    actual = run(checkpointed)
    _assert_same_gradients(actual, expected)


@pytest.mark.parametrize("inner_wrapper", ["raw", "backend"])
def test_kda_sp_nested_ac_matches_plain(monkeypatch, inner_wrapper):
    """A checkpointed region inside another checkpoint keeps the plain gradients."""
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    inner = _checkpointed_region(module, inner_wrapper)

    def gradients(forward):
        for parameter in module.parameters():
            parameter.grad = None
        hidden = hidden_values.clone().requires_grad_(True)
        output = forward(hidden)
        output.sum().backward()
        return (hidden.grad, *(p.grad for p in module.parameters()))

    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = gradients(lambda x: module(x, cu_seqlens=cu_seqlens)[0])
    actual = gradients(
        lambda x: checkpoint(inner, x, use_reentrant=False)
    )
    _assert_same_gradients(actual, expected)


def test_kda_sp_ac_output_inplace_change_matches_plain(monkeypatch):
    """An in-place change of the output before an AC backward keeps the gradients."""
    module = _kda_layer(monkeypatch, no_kda_lora=False)
    torch.manual_seed(1)
    hidden_values = torch.randn(1, 2, HIDDEN_SIZE, dtype=torch.float64)
    forward = _checkpointed_region(module, "backend")

    def gradients(forward):
        for parameter in module.parameters():
            parameter.grad = None
        hidden = hidden_values.clone().requires_grad_(True)
        output = forward(hidden)
        output.add_(1)
        output.sum().backward()
        return (hidden.grad, *(p.grad for p in module.parameters()))

    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = gradients(lambda x: module(x, cu_seqlens=cu_seqlens)[0])
    actual = gradients(forward)
    _assert_same_gradients(actual, expected)


@pytest.mark.parametrize("no_kda_lora", [True, False])
def test_kda_sp_batched_forward_keeps_one_plain_graph(monkeypatch, no_kda_lora):
    """A batch larger than one keeps a plain graph with no side-stream work.

    Every exchange of a larger batch runs on the compute stream, so there
    is nothing to overlap: no event is recorded or waited, no stage is cut
    out of the graph, and the plain backward frees each stage as it goes
    instead of retaining them all.
    """
    log = []
    module = _kda_layer(monkeypatch, no_kda_lora, log=log)
    torch.manual_seed(1)
    hidden_values = torch.randn(2, 2, HIDDEN_SIZE, dtype=torch.float64)
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)

    stage_calls = []
    original_stage_grad = attention._stage_grad

    def counting_stage_grad(*args, **kwargs):
        stage_calls.append(1)
        return original_stage_grad(*args, **kwargs)

    monkeypatch.setattr(attention, "_stage_grad", counting_stage_grad)

    def gradients(forward):
        for parameter in module.parameters():
            parameter.grad = None
        hidden = hidden_values.clone().requires_grad_(True)
        output = forward(hidden)
        output.sum().backward()
        return (hidden.grad, *(p.grad for p in module.parameters()))

    def region(x):
        return module(x, cu_seqlens=cu_seqlens)[0]

    with pytest.MonkeyPatch.context() as plain_patch:
        _install_plain_kda(plain_patch)
        expected = gradients(region)
    actual = gradients(region)
    _assert_same_gradients(actual, expected)

    assert stage_calls == []
    assert not any(entry.startswith(("record:", "wait:")) for entry in log)
    assert "wait_stream" not in log
    exchanges = [entry for entry in log if entry.startswith("exch:")]
    assert exchanges and all(entry.endswith("@compute") for entry in exchanges)

    # A forward without gradients records nothing either.
    del log[:]
    with torch.no_grad():
        module(hidden_values.clone(), cu_seqlens=cu_seqlens)
    assert not any(entry.startswith(("record:", "wait:")) for entry in log)
    assert "wait_stream" not in log
