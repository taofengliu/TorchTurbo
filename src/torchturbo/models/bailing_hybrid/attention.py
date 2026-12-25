"""Shared training attention adapters for Bailing text and vision-language models."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple

import torch
from torch import nn
from torch.autograd.graph import GradientEdge
from torch.distributed import ProcessGroup

from torchturbo.runtime import get_device_runtime


def patch_rms_norm(norm_cls: type[nn.Module]) -> None:
    """Route the supplied RMSNorm class through the device operator dispatcher."""
    from torchturbo.ops import ops

    def rms_norm_forward(
        module: nn.Module, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return ops.rms_norm(hidden_states, module.weight, module.variance_epsilon)

    norm_cls.forward = rms_norm_forward


_KDARoot = torch.Tensor | GradientEdge | None


@contextmanager
def _stand_in_parameters(module: nn.Module) -> Iterator[dict[int, torch.Tensor]]:
    """Replace every parameter of ``module`` by a leaf that shares its data.

    Differentiating a stage with respect to a stand-in leaves the gradient
    accumulator of the parameter, and with it the hooks registered on the
    parameter, untouched. The outer graph then runs the hooks once, on the
    total gradient that the Function returns.

    The mapping gives the stand-in of a parameter by the id of the
    parameter.
    """
    stand_ins: dict[int, torch.Tensor] = {}
    replaced: list[tuple[nn.Module, str, nn.Parameter]] = []
    for owner in module.modules():
        for name, parameter in owner._parameters.items():
            # A parameter registered as None has no data to stand in for.
            if parameter is None:
                continue
            key = id(parameter)
            if key not in stand_ins:
                stand_ins[key] = parameter.detach().requires_grad_(
                    parameter.requires_grad
                )
            replaced.append((owner, name, parameter))
            owner._parameters[name] = stand_ins[key]
    try:
        yield stand_ins
    finally:
        for owner, name, parameter in reversed(replaced):
            owner._parameters[name] = parameter


def _stage_grad(
    roots: tuple[_KDARoot, ...],
    grad_outputs: tuple[torch.Tensor | None, ...],
    inputs: tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Differentiate one stage of the recorded KDA attention graph.

    A stage is the slice of the forward graph between two exchanges, so it
    can run on the compute stream while earlier gradients travel on the
    side stream. A root whose gradient has not arrived (``None``) or that
    needs none is skipped: nothing below it needs a gradient either. An
    input that is ``None``, needs no gradient or lies outside the stage
    gets ``None``.

    The graph is retained so every recorded stage stays available and the
    backward of the Function can run more than once.
    """
    active = [
        (root, grad_output)
        for root, grad_output in zip(roots, grad_outputs)
        if grad_output is not None and root is not None
    ]
    wanted = [
        index
        for index, candidate in enumerate(inputs)
        if candidate is not None and candidate.requires_grad
    ]
    if not active or not wanted:
        return (None,) * len(inputs)
    grads = torch.autograd.grad(
        tuple(root for root, _ in active),
        [inputs[index] for index in wanted],
        [grad_output for _, grad_output in active],
        retain_graph=True,
        allow_unused=True,
    )
    results: list[torch.Tensor | None] = [None] * len(inputs)
    for index, grad in zip(wanted, grads):
        results[index] = grad
    return tuple(results)


def _scatters_sequence(name: str) -> bool:
    """Whether the exchange of ``name`` gathers heads and scatters the sequence.

    Every exchange gathers the sequence of a local projection. Only the
    exchange of the recurrent output goes the other way: it brings the head
    shards back to the rank that holds their sequence. A gradient takes the
    inverse of the exchange of its boundary.
    """
    return name == "o"


class _KDABoundaries(NamedTuple):
    """Stage boundaries of one KDA forward.

    Every boundary pairs the root produced by the stage below with the leaf
    that the stage above starts from. An exchange gathers its input into the
    leaf, and a cut detaches its input in place. Either entry is ``None``
    when the root needs no gradient. The leaves isolate stages, and the
    Function backward sums contributions to parameters shared by stages.
    """

    q: _KDARoot
    q_exchanged: torch.Tensor | None
    k: _KDARoot
    k_exchanged: torch.Tensor | None
    v: _KDARoot
    v_exchanged: torch.Tensor | None
    g: _KDARoot
    g_exchanged: torch.Tensor | None
    beta: _KDARoot
    beta_exchanged: torch.Tensor | None
    q_conv: _KDARoot
    q_conv_cut: torch.Tensor | None
    k_conv: _KDARoot
    k_conv_cut: torch.Tensor | None
    v_conv: _KDARoot
    v_conv_cut: torch.Tensor | None
    o: _KDARoot
    o_exchanged: torch.Tensor | None
    gate: _KDARoot
    gate_cut: torch.Tensor | None


class _KDAStages:
    """Exchange bookkeeping for one sequence-parallel KDA attention forward.

    Every Ulysses exchange of the forward passes through :meth:`exchange`.
    The sent tensor is detached so that the exchange stays out of the
    autograd graph, and the result re-enters as a leaf only when the sent
    tensor needs a gradient. ``boundaries`` maps :class:`_KDABoundaries`
    field names to their roots and leaves. Without sequence parallelism
    there are no boundaries: an exchange is the identity and a cut keeps
    the tensor in the graph of its producer.

    The backward sends each gradient through the inverse exchange with
    :meth:`exchange_grad`, which records an event on the side stream. The
    stage that consumes the gradient waits for that event only, through
    :meth:`wait_grad`.
    """

    def __init__(
        self,
        sp_group: ProcessGroup | None,
        sp_size: int,
        a2a_stream: Any,
        qkv_events: dict[str, Any],
        grad_events: dict[str, Any],
        gather_sequence: Any,
        gather_heads: Any,
    ) -> None:
        self.sp_group = sp_group
        self.sp_size = sp_size
        self.a2a_stream = a2a_stream
        self.qkv_events = qkv_events
        self.grad_events = grad_events
        self.gather_sequence = gather_sequence
        self.gather_heads = gather_heads
        self.boundaries: dict[str, _KDARoot] = {}

    def _exchange(self, exchange: Any, tensor: torch.Tensor) -> torch.Tensor:
        return exchange(
            tensor,
            seq_dim=1,
            head_dim=2,
            sp_group=self.sp_group,
            sp_size=self.sp_size,
            a2a_stream=self.a2a_stream,
        )

    def exchange(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """Gather the sequence across SP ranks, or gather heads for the output.

        The result is a leaf that needs a gradient only when the sent tensor
        does, so a frozen branch saves nothing downstream of its gather. A
        QKV gather records the event its convolution waits for.
        """
        if self.sp_size == 1:
            return tensor
        sent = tensor
        if _scatters_sequence(name):
            exchange = self.gather_heads
        else:
            exchange = self.gather_sequence
        tensor = self._exchange(exchange, sent.detach())
        if name in self.qkv_events:
            self.qkv_events[name].record(self.a2a_stream)
        leaf_name = f"{name}_exchanged"
        if not sent.requires_grad:
            self.boundaries[name] = None
            self.boundaries[leaf_name] = None
            return tensor
        leaf = tensor.requires_grad_(True)
        # The root of an input projection is a gradient edge: it locates the
        # node of the projection without keeping the projection output alive
        # until the backward. The output exchange keeps its tensor, which
        # shares storage with the leaf above it either way.
        root: _KDARoot = sent
        if name in ("q", "k", "v", "g", "beta"):
            root = torch.autograd.graph.get_gradient_edge(sent)
        self.boundaries[name] = root
        self.boundaries[leaf_name] = leaf
        return leaf

    def cut(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """Start the next stage at ``tensor``, which becomes a leaf of its own.

        The tensor is the root of the stage that produced it, and the leaf
        takes its place downstream. The leaf needs a gradient only when the
        tensor does. Without sequence parallelism there is no staged
        backward, so the tensor stays in the graph of its producer.
        """
        if self.sp_size == 1:
            return tensor
        leaf_name = f"{name}_cut"
        if not tensor.requires_grad:
            self.boundaries[name] = None
            self.boundaries[leaf_name] = None
            return tensor
        leaf = tensor.detach().requires_grad_(True)
        self.boundaries[name] = tensor
        self.boundaries[leaf_name] = leaf
        return leaf

    def exchange_grad(
        self, name: str, grad: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Send a gradient back through the exchange of the same name.

        A gradient that stayed ``None`` has no stage below it, so no
        exchange is sent and :meth:`wait_grad` does not wait for one.
        """
        if grad is None:
            return None
        if _scatters_sequence(name):
            exchange = self.gather_sequence
        else:
            exchange = self.gather_heads
        grad = self._exchange(exchange, grad)
        self.grad_events[name].record(self.a2a_stream)
        return grad

    def wait_grad(self, name: str, grad: torch.Tensor | None) -> None:
        """Let the compute stream wait for the gradient exchange of the same name.

        A gradient that stayed ``None`` was not exchanged, so there is
        nothing to wait for.
        """
        if grad is not None:
            get_device_runtime().current_stream().wait_event(self.grad_events[name])


def patch_kda_forward(
    attention_cls: type[nn.Module],
    sp_group: ProcessGroup | None,
    sp_size: int,
    sp_rank: int,
) -> None:
    """Install packed KDA training with sequence gathering and head sharding.

    The wrapped forward receives global packed boundaries as the
    ``cu_seqlens`` keyword; convolutions and KDA share them while their
    parameters are sliced by head for sequence parallelism. With sequence
    parallelism and a batch size of one, all exchanges share one side
    stream: each QKV gather launches right after its projection and records
    an event on that stream, so its convolution waits only on that gather
    and overlaps the exchanges still in flight. A larger batch runs every
    exchange on the compute stream, in step with the computation.

    A training forward under sequence parallelism runs through
    :class:`_KDASequenceParallel`, whose backward exchanges each gradient
    on the same side stream as soon as the gradient exists. The batch size
    of one applies to it as well: a larger batch exchanges the gradients on
    the compute stream, in step with the computation.
    """
    from fla.modules.fused_norm_gate import rms_norm_gated

    from torchturbo.models.modules.attention.ulysses.ulysses import (
        gather_heads_scatter_seq,
        gather_seq_scatter_heads,
    )
    from torchturbo.ops import ops
    from torchturbo.ops.packed_params import get_packed_params

    a2a_stream = None
    qkv_events: dict[str, Any] = {}
    grad_events: dict[str, Any] = {}
    if sp_size > 1:
        device_runtime = get_device_runtime()
        a2a_stream = device_runtime.new_stream()
        # Each step re-records and re-waits the same events, so they are
        # created once: three on the gathers of q, k and v, and one per
        # gradient exchange of the backward below.
        qkv_events = {
            name: device_runtime.new_event() for name in ("q", "k", "v")
        }
        grad_events = {
            name: device_runtime.new_event()
            for name in ("o", "g", "beta", "q", "k", "v")
        }

    def make_stages() -> _KDAStages:
        return _KDAStages(
            sp_group,
            sp_size,
            a2a_stream,
            qkv_events,
            grad_events,
            gather_seq_scatter_heads,
            gather_heads_scatter_seq,
        )

    def get_parameter_local_cp(weight: torch.Tensor, dim: int) -> torch.Tensor:
        if sp_size == 1:
            return weight

        slices = [slice(None)] * weight.dim()
        dim_size = weight.size(dim=dim)
        slices[dim] = slice(
            sp_rank * dim_size // sp_size, (sp_rank + 1) * dim_size // sp_size
        )
        return weight[tuple(slices)]

    def norm_forward(
        module: nn.Module,
        x: torch.Tensor,
        g: torch.Tensor,
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return rms_norm_gated(
            x,
            g,
            module.weight,
            None,
            module.activation,
            residual=residual,
            eps=module.eps,
            prenorm=prenorm,
            residual_in_fp32=residual_in_fp32,
        )

    def run_kda(
        self: nn.Module,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        packed_params: Any,
        stages: _KDAStages,
    ) -> torch.Tensor:
        # Each gather launches right after its projection so the exchanges
        # pipeline against the remaining projections and convolutions; the
        # event recorded behind a gather marks its completion, and only its
        # convolution waits on it.
        q = stages.exchange("q", self.q_proj(hidden_states))
        k = stages.exchange("k", self.k_proj(hidden_states))
        v = stages.exchange("v", self.v_proj(hidden_states))

        # Compute g, beta from padded hidden_states (always [B, T/sp, H]
        # format), before the convolutions so they overlap the exchanges
        # still in flight.
        if self.no_kda_lora:
            g = self.f_proj(hidden_states)
        else:
            g = self.f_b_proj(self.f_a_proj(hidden_states))
        beta = self.b_proj(hidden_states).float()
        # Launched before the convolutions so these exchanges finish while
        # the convolutions run; the wait at the chunk consumer below covers
        # them.
        g = stages.exchange("g", g)
        beta = stages.exchange("beta", beta)

        # Every convolution must reset at the same boundaries as recurrent KDA.
        if sp_size > 1:
            get_device_runtime().current_stream().wait_event(qkv_events["q"])
        q, _ = ops.causal_conv1d(
            x=q,
            weight=get_parameter_local_cp(self.q_conv1d.weight, dim=0).squeeze(1),
            bias=get_parameter_local_cp(self.q_conv1d.bias, dim=0)
            if self.q_conv1d.bias is not None
            else None,
            activation=self.q_conv1d.activation,
            initial_state=None,
            output_final_state=False,
            packed_params=packed_params,
        )
        # The conv outputs and the output gate end a stage. The leaf starts
        # the next one, so the backward of the stage above cannot reach the
        # parameters of the stage below.
        q = stages.cut("q_conv", q)
        if sp_size > 1:
            get_device_runtime().current_stream().wait_event(qkv_events["k"])
        k, _ = ops.causal_conv1d(
            x=k,
            weight=get_parameter_local_cp(self.k_conv1d.weight, dim=0).squeeze(1),
            bias=get_parameter_local_cp(self.k_conv1d.bias, dim=0)
            if self.k_conv1d.bias is not None
            else None,
            activation=self.k_conv1d.activation,
            initial_state=None,
            output_final_state=False,
            packed_params=packed_params,
        )
        k = stages.cut("k_conv", k)
        if sp_size > 1:
            get_device_runtime().current_stream().wait_event(qkv_events["v"])
        v, _ = ops.causal_conv1d(
            x=v,
            weight=get_parameter_local_cp(self.v_conv1d.weight, dim=0).squeeze(1),
            bias=get_parameter_local_cp(self.v_conv1d.bias, dim=0)
            if self.v_conv1d.bias is not None
            else None,
            activation=self.v_conv1d.activation,
            initial_state=None,
            output_final_state=False,
            packed_params=packed_params,
        )
        v = stages.cut("v_conv", v)

        g = g.unflatten(-1, (-1, self.head_dim))

        if sp_size > 1:
            # Covers the gate/beta gathers trailing the QKV ones on the
            # shared stream.
            get_device_runtime().current_stream().wait_stream(a2a_stream)
            heads_per_rank = self.num_heads // sp_size
            start_head = sp_rank * heads_per_rank
            end_head = start_head + heads_per_rank
            A_log_local = self.A_log[start_head:end_head]
            start_ch = start_head * self.head_dim
            end_ch = end_head * self.head_dim
            dt_bias_local = self.dt_bias[start_ch:end_ch]
        else:
            A_log_local = self.A_log
            dt_bias_local = self.dt_bias

        o, _ = ops.kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log_local,
            dt_bias=dt_bias_local,
            initial_state=None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=self.safe_gate,
            lower_bound=self.lower_bound,
            cu_seqlens=cu_seqlens,
        )

        # o: [B, T, H/sp, V] -> [B, T/sp, H, V]. The scatter runs on the
        # shared a2a stream; the gather-side exchanges return contiguous
        # views, but this scattered layout needs an extra copy that
        # _all_to_all_single keeps on the a2a stream.
        o = stages.exchange("o", o)

        # Output gating uses the original local sequence and all of its heads.
        if self.no_kda_lora:
            g = self.g_proj(hidden_states)
        else:
            g = self.g_b_proj(self.g_a_proj(hidden_states))
        g = g.unflatten(-1, (-1, self.head_dim))
        if sp_size > 1:
            get_device_runtime().current_stream().wait_stream(a2a_stream)
        self.o_norm.forward = norm_forward.__get__(self.o_norm)
        o = self.o_norm(o, stages.cut("gate", g))
        return self.o_proj(o.flatten(-2))

    def sp_forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None, None]:
        assert past_key_value is None, "KDA training does not accept a KV cache."
        assert self.mode == "chunk", "Only chunk mode is supported in training."

        # Global packed boundaries ride with the forward kwargs; the a2a
        # gathers below rebuild the full sequence on each rank. Convolutions
        # consume cached metadata with the padded tail as a final sequence.
        _, q_len, _ = hidden_states.shape
        cu_seqlens = kwargs.get("cu_seqlens")
        packed_params = get_packed_params(cu_seqlens, q_len * sp_size)
        if packed_params is not None:
            cu_seqlens = packed_params.cu_seqlens

        # Staged exchanges cut the autograd graph, so a training forward
        # under sequence parallelism goes through the Function. Every
        # parameter of the layer is an input of the Function: a parameter
        # added to a projection later, such as a LoRA weight, receives its
        # gradient as well. A forward without gradients records nothing.
        if sp_size > 1 and torch.is_grad_enabled():
            o = _KDASequenceParallel.apply(
                self, run_kda, make_stages(), cu_seqlens, packed_params,
                hidden_states, *self.parameters(),
            )
        else:
            o = run_kda(self, hidden_states, cu_seqlens, packed_params, make_stages())
        return o, None, None

    attention_cls.forward = sp_forward


class _KDASequenceParallel(torch.autograd.Function):
    """Sequence-parallel KDA attention whose backward overlaps exchanges with compute.

    The forward runs the attention on a detached leaf of ``hidden_states``
    and on stand-ins of the parameters, and records the exchange boundaries
    (:class:`_KDABoundaries`). Every parameter of the layer is an input of
    the Function, so each one gets its gradient from the backward. The
    backward walks the recorded graph stage by stage on the compute stream:
    a stage hands the gradient of its boundary to the side stream as soon as
    the gradient exists, and the stage that consumes it waits only for that
    exchange. The last wait covers every exchange, so the side stream is
    idle when the backward returns.

    The five local projection roots are gradient edges, so their activation
    data is not retained just to keep the graph reachable. The other roots,
    boundary leaves, hidden states, parameter stand-ins, and output stay
    saved.

    Every stage of the backward is an autograd call of its own. Under a
    checkpoint with ``use_reentrant=False``, an unpack recomputes the
    checkpointed region once per autograd call, so a backward that does not
    run under ``torch.utils.checkpoint.GraphExecGroup`` recomputes the
    region once per stage. The group, which the engine supplies around the
    backward, recomputes the region once for all of them.

    Second-order gradients are not supported: the recorded graph is
    detached from ``hidden_states``, and the backward raises when it runs
    with gradients enabled. The returned output shares its version counter
    with the saved output, so modifying either in place before the backward
    raises like modifying a saved tensor. A parameter's ``register_hook``
    runs once per backward, on the total gradient that the Function
    returns, as in a plain autograd graph.
    """

    @staticmethod
    def forward(
        ctx: Any,
        attention: nn.Module,
        run: Callable[..., torch.Tensor],
        stages: _KDAStages,
        cu_seqlens: torch.Tensor | None,
        packed_params: Any,
        hidden_states: torch.Tensor,
        *parameters: torch.Tensor,
    ) -> torch.Tensor:
        with torch.enable_grad():
            hidden_leaf = hidden_states.detach().requires_grad_(
                ctx.needs_input_grad[5]
            )
            # The recorded graph uses stand-ins of the parameters, so no
            # stage reaches the hook of a parameter.
            with _stand_in_parameters(attention) as stand_in_of:
                out = run(attention, hidden_leaf, cu_seqlens, packed_params, stages)
        stand_ins = tuple(
            stand_in_of[id(parameter)] for parameter in parameters
        )
        output = out.detach()
        if not out.requires_grad:
            # Nothing in the computation takes a gradient, for example when
            # only a parameter outside of it is trainable. The output then
            # has no grad_fn, like the output of the plain path.
            ctx.mark_non_differentiable(output)
        boundaries = _KDABoundaries(**stages.boundaries)
        ctx.boundary_edges = {
            name: value
            for name, value in boundaries._asdict().items()
            if isinstance(value, GradientEdge)
        }
        saved_boundaries = boundaries._replace(
            **{name: None for name in ctx.boundary_edges}
        )
        # Boundary ownership moves from the stages to the Function and is
        # released with its saved tensors and gradient edges.
        stages.boundaries = {}
        ctx.stages = stages
        # One saved stand-in lines up with one parameter input of the
        # Function, and the parameters themselves stay with the module.
        ctx.save_for_backward(hidden_leaf, out, *saved_boundaries, *stand_ins)
        return output

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "Sequence-parallel KDA attention does not support "
                "create_graph=True or second-order gradients."
            )
        stages = ctx.stages
        hidden, out, *rest = ctx.saved_tensors
        num_boundaries = len(_KDABoundaries._fields)
        boundaries = _KDABoundaries._make(rest[:num_boundaries])._replace(
            **ctx.boundary_edges
        )
        stand_ins = rest[num_boundaries:]
        # The gradient of the hidden states leads those of the parameters, so
        # one slot aligns with one input of the Function.
        accumulated: list[torch.Tensor | None] = [None] * (len(stand_ins) + 1)

        def differentiate(
            roots: tuple[_KDARoot, ...],
            grad_outputs: tuple[torch.Tensor | None, ...],
            leaves: tuple[torch.Tensor | None, ...] = (),
        ) -> tuple[torch.Tensor | None, ...]:
            """Run one stage and bank the hidden and parameter gradients it yields.

            The stage reaches ``hidden`` and the stand-in of every parameter
            of the layer; those outside the stage yield ``None``. The
            gradients of ``leaves`` go to the caller.
            """
            grads = _stage_grad(
                roots, grad_outputs, (hidden, *leaves, *stand_ins)
            )
            first_parameter = 1 + len(leaves)
            for index, grad in enumerate((grads[0], *grads[first_parameter:])):
                if grad is not None:
                    total = accumulated[index]
                    accumulated[index] = grad if total is None else total + grad
            return grads[1:first_parameter]

        # Output projection and gated norm. One pass produces both the leaf
        # gradients and the parameter gradients. The output gate then runs
        # on the compute stream under the output exchange.
        grad_o_local, grad_gate = differentiate(
            (out,),
            (grad_output,),
            (boundaries.o_exchanged, boundaries.gate_cut),
        )
        # Each gradient is released once the side stream or the stage below
        # has consumed it, so its buffer is reused while exchanges are still
        # in flight.
        grad_o = stages.exchange_grad("o", grad_o_local)
        del grad_o_local
        differentiate((boundaries.gate,), (grad_gate,))
        del grad_gate

        # Recurrent KDA starts once its exchanged output gradient arrives.
        stages.wait_grad("o", grad_o)
        grad_q_conv, grad_k_conv, grad_v_conv, grad_g, grad_beta = differentiate(
            (boundaries.o,),
            (grad_o,),
            (
                boundaries.q_conv_cut,
                boundaries.k_conv_cut,
                boundaries.v_conv_cut,
                boundaries.g_exchanged,
                boundaries.beta_exchanged,
            ),
        )
        del grad_o

        # The gate gradients leave before the convolution backward, which
        # runs under them.
        grad_g = stages.exchange_grad("g", grad_g)
        grad_beta = stages.exchange_grad("beta", grad_beta)
        grad_q, grad_k, grad_v = differentiate(
            (boundaries.q_conv, boundaries.k_conv, boundaries.v_conv),
            (grad_q_conv, grad_k_conv, grad_v_conv),
            (
                boundaries.q_exchanged,
                boundaries.k_exchanged,
                boundaries.v_exchanged,
            ),
        )
        del grad_q_conv, grad_k_conv, grad_v_conv
        # The convolution input gradients leave as soon as they exist.
        grad_q = stages.exchange_grad("q", grad_q)
        grad_k = stages.exchange_grad("k", grad_k)
        grad_v = stages.exchange_grad("v", grad_v)

        # Input-side projections. Each waits only for its own exchange.
        stages.wait_grad("g", grad_g)
        stages.wait_grad("beta", grad_beta)
        differentiate((boundaries.g, boundaries.beta), (grad_g, grad_beta))
        del grad_g, grad_beta
        stages.wait_grad("q", grad_q)
        differentiate((boundaries.q,), (grad_q,))
        del grad_q
        stages.wait_grad("k", grad_k)
        differentiate((boundaries.k,), (grad_k,))
        del grad_k
        stages.wait_grad("v", grad_v)
        differentiate((boundaries.v,), (grad_v,))

        return (None, None, None, None, None, *accumulated)
