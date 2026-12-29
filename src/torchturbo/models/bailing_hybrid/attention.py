"""Shared training attention adapters for Bailing text and vision-language models."""

import itertools
import types
import weakref
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.autograd.graph import GradientEdge, Node
from torch.distributed import ProcessGroup
from torch.utils.checkpoint import _CheckpointFrame

from torchturbo.runtime import get_device_runtime


def patch_rms_norm(norm_cls: type[nn.Module]) -> None:
    """Route the supplied RMSNorm class through the device operator dispatcher."""
    from torchturbo.ops import ops

    def rms_norm_forward(
        module: nn.Module, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return ops.rms_norm(hidden_states, module.weight, module.variance_epsilon)

    norm_cls.forward = rms_norm_forward


@contextmanager
def _stand_in_parameters(module: nn.Module) -> Iterator[dict[int, torch.Tensor]]:
    """Replace every trainable parameter of ``module`` by a leaf sharing its data.

    Differentiating a stage with respect to a stand-in leaves the gradient
    accumulator of the parameter, and with it the hooks registered on the
    parameter, untouched. The outer graph then runs the hooks once, on the
    total gradient that the Function returns. A frozen parameter stands in
    for itself: no stage differentiates it, so it needs no leaf of its own.

    The mapping gives the stand-in of a parameter by the id of the
    parameter. An exception anywhere in the swap restores every parameter
    replaced so far.
    """
    stand_ins: dict[int, torch.Tensor] = {}
    replaced: list[tuple[nn.Module, str, nn.Parameter]] = []
    try:
        for owner in module.modules():
            for name, parameter in owner._parameters.items():
                # A parameter registered as None has no data to stand in for.
                if parameter is None:
                    continue
                key = id(parameter)
                if key not in stand_ins:
                    stand_ins[key] = (
                        parameter.detach().requires_grad_()
                        if parameter.requires_grad
                        else parameter
                    )
                if parameter.requires_grad:
                    replaced.append((owner, name, parameter))
                    owner._parameters[name] = stand_ins[key]
        yield stand_ins
    finally:
        for owner, name, parameter in replaced:
            owner._parameters[name] = parameter


def _walk_graph_nodes(start_nodes: Iterable[Node]) -> Iterator[Node]:
    """Yield each autograd node reachable from ``start_nodes`` exactly once.

    Dedup by the node itself: torch hashes a Node by its underlying C++
    object. The id() of its Python wrapper is unreliable, because a wrapper
    can be recreated after garbage collection and reuse an earlier id,
    which would skip a node.
    """
    seen: set = set()
    stack = list(start_nodes)
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        yield node
        stack.extend(next_node for next_node, _ in node.next_functions)


def _graph_trainable_leaves(roots: list[GradientEdge]) -> list[torch.Tensor]:
    """The trainable leaves that the recorded stage graphs reach.

    Each root ends one stage; the exchanges and cuts detach, so the stages
    are separate graphs and every root must be walked. A plain backward
    accumulates a gradient on each leaf reached. The staged backward returns
    gradients only for the hidden leaf, the boundary leaves and the
    parameter stand-ins, so any other leaf reached would silently receive
    none.
    """
    # AccumulateGrad is the node that accumulates a leaf's gradient; torch
    # exposes it only by its type name.
    return [
        node.variable
        for node in _walk_graph_nodes(root.node for root in roots)
        if type(node).__name__ == "AccumulateGrad"
    ]


def _trainable_tensor_names(
    module: nn.Module, tensors: list[torch.Tensor]
) -> list[str]:
    """Attribute names of the offending tensors, for the error message.

    Only the error path runs this scan. A tensor held in a list, tuple or
    dict attribute takes the name of its container; a tensor captured by a
    closure has no attribute name.
    """
    wanted = {id(tensor) for tensor in tensors}
    names: dict[int, str] = {}
    for module_name, owner in module.named_modules():
        prefix = f"{module_name}." if module_name else ""
        for name, value in vars(owner).items():
            # nn.Module keeps parameters and buffers in underscore-prefixed
            # dicts; named_buffers below covers the buffers.
            if name.startswith("_"):
                continue
            if isinstance(value, (list, tuple)):
                items = value
            elif isinstance(value, dict):
                items = value.values()
            else:
                items = (value,)
            for item in items:
                if isinstance(item, torch.Tensor) and id(item) in wanted:
                    names.setdefault(id(item), prefix + name)
    for name, buffer in module.named_buffers():
        if id(buffer) in wanted:
            names.setdefault(id(buffer), name)
    return [
        names.get(id(tensor), f"<unnamed tensor of shape {tuple(tensor.shape)}>")
        for tensor in tensors
    ]


def _stage_grad(
    roots: tuple[GradientEdge | None, ...],
    grad_outputs: tuple[torch.Tensor | None, ...],
    inputs: tuple[torch.Tensor | None, ...],
    wanted: list[int] | None = None,
    retain_graph: bool = True,
) -> tuple[torch.Tensor | None, ...]:
    """Differentiate one stage of the recorded KDA attention graph.

    A stage is the slice of the forward graph between two exchanges, so it
    can run on the compute stream while earlier gradients travel on the
    side stream. A root whose gradient has not arrived (``None``) or that
    needs none is skipped: nothing below it needs a gradient either. An
    input that is ``None``, needs no gradient or lies outside the stage
    gets ``None``. ``wanted`` supplies the indices of the gradient-bearing
    inputs when the caller has them precomputed.

    ``retain_graph`` keeps the stage available for a replay of the original
    forward graph. The staged backward passes ``False`` under a non-reentrant
    checkpoint, where each stage is differentiated once and a replay
    recomputes fresh stages, so freeing consumed stages lowers peak memory.
    """
    active = [
        (root, grad_output)
        for root, grad_output in zip(roots, grad_outputs)
        if grad_output is not None and root is not None
    ]
    if wanted is None:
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
        retain_graph=retain_graph,
        allow_unused=True,
    )
    results: list[torch.Tensor | None] = [None] * len(inputs)
    for index, grad in zip(wanted, grads):
        results[index] = grad
    return tuple(results)


class _KDAStages:
    """Exchange bookkeeping for one sequence-parallel KDA attention forward.

    Every Ulysses exchange of the forward passes through :meth:`exchange`.
    The sent tensor is detached so that the exchange stays out of the
    autograd graph, and the result re-enters as a leaf only when the sent
    tensor needs a gradient. ``roots`` maps each boundary name to the
    gradient edge that ends the stage below; ``leaves`` maps it to the leaf
    that starts the stage above. Either is ``None`` when the boundary needs
    no gradient. The leaves isolate stages, and the Function backward sums
    contributions to parameters shared by stages. Without sequence
    parallelism there are no boundaries: an exchange is the identity and a
    cut keeps the tensor in the graph of its producer.

    Every exchange gathers the sequence of a local projection. Only the
    exchange of the recurrent output ``o`` goes the other way: it brings the
    head shards back to the rank that holds their sequence. A gradient takes
    the inverse of the exchange of its boundary.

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
        self.roots: dict[str, GradientEdge | None] = {}
        self.leaves: dict[str, torch.Tensor | None] = {}

    def _gather_fn(self, name: str) -> Any:
        # The output exchange gathers heads back to the sequence rank; every
        # other exchange gathers the sequence of a local projection.
        return self.gather_heads if name == "o" else self.gather_sequence

    def _exchange(
        self, exchange: Any, tensor: torch.Tensor, a2a_stream: Any
    ) -> torch.Tensor:
        return exchange(
            tensor,
            seq_dim=1,
            head_dim=2,
            sp_group=self.sp_group,
            sp_size=self.sp_size,
            a2a_stream=a2a_stream,
        )

    def _register(
        self, name: str, sent: torch.Tensor, leaf: torch.Tensor | None
    ) -> None:
        """Record one boundary: the gradient edge below, its leaf above.

        The root is a gradient edge: it locates the node of the producer
        without keeping the sent tensor alive until the backward. A
        boundary that needs no gradient registers ``None`` on both sides,
        so the two dicts always share their keys and their ``None`` slots.
        """
        if leaf is None:
            self.roots[name] = None
            self.leaves[name] = None
        else:
            self.roots[name] = torch.autograd.graph.get_gradient_edge(sent)
            self.leaves[name] = leaf

    def exchange(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """Gather the sequence across SP ranks, or gather heads for the output.

        The result is a leaf that needs a gradient only when the sent tensor
        does, so a frozen branch saves nothing downstream of its gather. A
        QKV gather records the event its convolution waits for. The exchange
        copies, so the leaf shares no storage with the sent tensor that a
        saved root would pin.
        """
        if self.sp_size == 1:
            return tensor
        sent = tensor
        tensor = self._exchange(self._gather_fn(name), sent.detach(), self.a2a_stream)
        if name in self.qkv_events:
            self.qkv_events[name].record(self.a2a_stream)
        if not sent.requires_grad:
            self._register(name, sent, None)
            return tensor
        leaf = tensor.requires_grad_(True)
        self._register(name, sent, leaf)
        return leaf

    def cut(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """Start the next stage at ``tensor``, which becomes a leaf of its own.

        The tensor is the root of the stage that produced it, and the leaf
        takes its place downstream. The leaf shares storage with the tensor,
        so the root is a gradient edge that pins no activation beyond the
        leaf. The leaf needs a gradient only when the tensor does. Without
        sequence parallelism there is no staged backward, so the tensor
        stays in the graph of its producer.
        """
        if self.sp_size == 1:
            return tensor
        if not tensor.requires_grad:
            self._register(name, tensor, None)
            return tensor
        leaf = tensor.detach().requires_grad_(True)
        self._register(name, tensor, leaf)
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
        exchange = self.gather_sequence if name == "o" else self.gather_heads
        grad = self._exchange(exchange, grad, self.a2a_stream)
        self.grad_events[name].record(self.a2a_stream)
        return grad

    def wait_grad(self, name: str, grad: torch.Tensor | None) -> None:
        """Let the compute stream wait for the gradient exchange of the same name.

        A gradient that stayed ``None`` was not exchanged, so there is
        nothing to wait for.
        """
        if grad is not None:
            get_device_runtime().current_stream().wait_event(self.grad_events[name])

    def wait_qkv(self, name: str) -> None:
        """Let the convolution of ``name`` wait for its own gather only."""
        if self.sp_size > 1:
            get_device_runtime().current_stream().wait_event(self.qkv_events[name])

    def wait_trailing_exchanges(self) -> None:
        """Let the compute stream wait for the exchanges trailing the QKV ones.

        Covers the gate/beta gathers after the QKV gathers, and the output
        scatter, all on the shared side stream.
        """
        if self.sp_size > 1:
            get_device_runtime().current_stream().wait_stream(self.a2a_stream)


class _KDAPlainStages(_KDAStages):
    """Stages of one plain autograd graph, for a batch larger than one.

    Every exchange of a larger batch runs on the compute stream in step
    with the computation, so there is nothing to overlap and nothing to
    gain from cutting the graph: the exchanges keep their autograd edge, a
    cut is the identity, and no event is recorded or waited. Under
    gradients the backward is one plain autograd call that frees each
    stage as it goes.
    """

    def exchange(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        if self.sp_size == 1:
            return tensor
        return self._exchange(self._gather_fn(name), tensor, None)

    def cut(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    def wait_qkv(self, name: str) -> None:
        return None

    def wait_trailing_exchanges(self) -> None:
        return None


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

    A training forward under sequence parallelism with a batch size of one
    runs through :class:`_KDASequenceParallel`, whose backward exchanges
    each gradient on the same side stream as soon as the gradient exists.
    A larger batch exchanges on the compute stream with nothing to
    overlap, so it keeps one plain autograd graph instead.

    The patch replaces the forward of the class, so it supports one SP
    configuration per attention class per process: parallelizing another
    model with a different SP configuration installs over it and the last
    install wins. Reinstalling releases the previous stream and events
    for garbage collection. A non-reentrant checkpoint recomputes through
    the CURRENT class forward, so reinstalling with a different SP
    configuration between a checkpointed forward and its backward makes the
    recompute run the new install on the old graph and fail; reinstall only
    while no checkpointed graph is pending, or keep the configuration.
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

    def make_stages(plain: bool = False) -> _KDAStages:
        stages_cls = _KDAPlainStages if plain else _KDAStages
        return stages_cls(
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
        # The conv outputs and the output gate end a stage. The leaf starts
        # the next one, so the backward of the stage above cannot reach the
        # parameters of the stage below.
        conv_inputs = {"q": q, "k": k, "v": v}
        conv_outputs = {}
        for name, conv1d in (
            ("q", self.q_conv1d),
            ("k", self.k_conv1d),
            ("v", self.v_conv1d),
        ):
            stages.wait_qkv(name)
            conv_out, _ = ops.causal_conv1d(
                x=conv_inputs[name],
                weight=get_parameter_local_cp(conv1d.weight, dim=0).squeeze(1),
                bias=get_parameter_local_cp(conv1d.bias, dim=0)
                if conv1d.bias is not None
                else None,
                activation=conv1d.activation,
                initial_state=None,
                output_final_state=False,
                packed_params=packed_params,
            )
            conv_outputs[name] = stages.cut(f"{name}_conv", conv_out)
        q, k, v = conv_outputs["q"], conv_outputs["k"], conv_outputs["v"]

        g = g.unflatten(-1, (-1, self.head_dim))

        # Covers the gate/beta gathers trailing the QKV ones on the shared
        # stream (batch of one; a no-op for a larger batch).
        stages.wait_trailing_exchanges()
        # The beta exchange above already enforces num_heads % sp_size == 0
        # at runtime, so the head and channel slices below stay exact.
        A_log_local = get_parameter_local_cp(self.A_log, dim=0)
        dt_bias_local = get_parameter_local_cp(self.dt_bias, dim=0)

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

        # o: [B, T, H/sp, V] -> [B, T/sp, H, V]. With a batch of one the
        # scatter runs on the shared a2a stream; the gather-side exchanges
        # return contiguous views, but this scattered layout needs an extra
        # copy that _all_to_all_single keeps on the a2a stream. A larger
        # batch scatters on the compute stream instead.
        o = stages.exchange("o", o)

        # Output gating uses the original local sequence and all of its heads.
        if self.no_kda_lora:
            g = self.g_proj(hidden_states)
        else:
            g = self.g_b_proj(self.g_a_proj(hidden_states))
        g = g.unflatten(-1, (-1, self.head_dim))
        stages.wait_trailing_exchanges()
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
        # gradient as well. A larger batch exchanges on the compute stream
        # with nothing to overlap; it keeps one plain autograd graph whose
        # backward frees each stage as it goes. A forward without gradients
        # records nothing.
        if sp_size > 1 and hidden_states.size(0) > 1:
            stages = make_stages(plain=True)
            o = run_kda(self, hidden_states, cu_seqlens, packed_params, stages)
        elif sp_size > 1 and torch.is_grad_enabled():
            o = _KDASequenceParallel.apply(
                self, run_kda, make_stages(), cu_seqlens, packed_params,
                hidden_states, *self.parameters(),
            )
        else:
            o = run_kda(self, hidden_states, cu_seqlens, packed_params, make_stages())
        return o, None, None

    attention_cls.forward = sp_forward


def _checkpoint_phase() -> str | None:
    """The non-reentrant checkpoint phase of the running forward.

    Returns "original" in the first forward of a checkpointed region,
    "recompute" inside its recomputation, and None outside checkpointing.
    The checkpoint's pack hook closes over its frame: directly in the
    original forward, through a weakref in the recompute. A user hook
    pushed inside the region sits on top and has no such frame; a
    non-function hook has no closure protocol to inspect at all. Both
    return None, which keeps the plain saved-leaf behavior.

    Returns:
        The phase name, or None when no checkpoint frame is visible.
    """
    # Private torch APIs, pinned to 2.10. The bool is ignore_is_tracing: read
    # the top hook regardless of tracing state.
    # Reading the hook stack has no side effects.
    top = torch._C._autograd._top_saved_tensors_default_hooks(True)
    if top is None:
        return None
    pack = top[0]
    if not isinstance(pack, types.FunctionType):
        # partial / callable-object hooks carry no closure protocol, and a
        # bound method on top of the stack is necessarily a user hook;
        # torch's own checkpoint packs are plain functions.
        return None
    frame_ref = None
    for cell in pack.__closure__ or ():
        try:
            value = cell.cell_contents
        except ValueError:  # empty closure cell
            continue
        if isinstance(value, _CheckpointFrame):
            return "original"
        if isinstance(value, weakref.ReferenceType):
            frame_ref = value
    if frame_ref is not None and isinstance(frame_ref(), _CheckpointFrame):
        return "recompute"
    return None


class _KDASequenceParallel(torch.autograd.Function):
    """Sequence-parallel KDA attention whose backward overlaps exchanges with compute.

    The forward runs the attention on a detached leaf of ``hidden_states``
    and on stand-ins of the parameters, and records the exchange boundaries.
    Every parameter of the layer is an input of the Function, so each one
    gets its gradient from the backward. A trainable tensor that the
    computation reads must be a parameter: the forward walks the recorded
    graph and rejects any other trainable leaf, whose gradient the backward
    cannot return. A trainable tensor the forward never reads is ordinary
    state and passes. The backward walks the recorded graph stage by stage
    on the compute stream: a stage hands the gradient of its boundary to the
    side stream as soon as the gradient exists, and the stage that consumes
    it waits only for that exchange. The last wait covers every exchange, so
    the side stream is idle when the backward returns.

    The exchange roots, the cut roots and the output root are gradient
    edges, so their activation data is not retained just to keep the graph
    reachable. Without activation checkpointing the boundary leaves, hidden
    states and parameter stand-ins stay saved until the backward returns.
    Under a non-reentrant checkpoint the original forward saves only a
    frozen probe of the layer input: any saved trainable leaf or gradient
    edge would pin this layer's activations until the output graph dies.
    Unpacking the probe in the backward recomputes the region, and the
    recomputed forward stashes its fresh graph on the attention module for
    the backward to differentiate. Nothing stays pinned between the forward
    and the backward, whatever ops surround the layer in its region.

    Every stage of the backward is an autograd call of its own. Under a
    checkpoint with ``use_reentrant=False`` the stages differentiate the
    recomputed graph, whose saved tensors unpack without reaching the
    checkpoint again, so the region recomputes once per backward call and no
    ``torch.utils.checkpoint.GraphExecGroup`` is needed.

    The recorded graph is private to the staged backward. An external
    autograd path through a layer-internal activation is not supported,
    and unsupported does not always mean an error. An auxiliary loss on a
    captured leaf (the detached hidden leaf or a boundary leaf) silently
    loses its contribution: the auxiliary gradient accumulates on the
    leaf, which the staged backward never reads. An auxiliary loss on a
    stage-internal activation raises when a plain backward frees the
    stage before the Function differentiates it, but silently loses its
    contribution under ``retain_graph=True`` or any ``autograd.grad`` call
    -- even one requesting every parameter, because the auxiliary branch
    reaches only the detached stand-in leaves and is pruned away before it
    runs. Differentiate the layer output instead.

    An FSDP unit must sit at the attention layer or above: a unit on a
    sub-projection rewrites its parameters to the real unsharded ones in
    its pre-forward hook, after the attention-level stand-in swap, and
    the trainable-leaf check rejects them.

    Without a non-reentrant checkpoint each stage retains its graph so the
    backward can run more than once, as with an outer ``retain_graph=True``.
    Every stage's saved activations then stay alive until the backward
    returns, so the peak backward memory is higher than a plain backward that
    frees each stage as it goes. Under a non-reentrant checkpoint a stage is
    freed once it is differentiated, and every backward call recomputes the
    region afresh.

    An attention module must not serve two calls inside one checkpoint
    region, even on the same input: the stash holds one recomputed graph,
    and the backward raises a stale-stash error when a later call overwrote
    it or another call's backward already consumed it. An in-place rewrite
    of the layer input through ``.data`` between the calls escapes the stash
    guard, as it escapes the version checks of any checkpointed graph. A
    backward pruned before it reaches the layer, or one that fails while
    the recompute runs, leaves the recomputed stash on the module until the
    next checkpointed forward; while it holds gradient edges the module
    cannot be deep-copied or pickled.

    Second-order gradients are not supported: the recorded graph is
    detached from ``hidden_states``, and the backward raises when it runs
    with gradients enabled. Unfreezing a parameter between the forward and
    the backward under a non-reentrant checkpoint raises as well: the
    recompute runs different operations, whose saved-tensor count or
    metadata check (or the Function's gradient-count check) fails. A
    ``use_reentrant=True`` checkpoint inside the layer body is
    unsupported too: the staged backward differentiates with ``inputs``,
    which reentrant checkpointing rejects. The output is not saved, so the
    caller may modify it in place
    before the backward, as with a plain autograd graph. A parameter's
    ``register_hook`` runs once per backward, on the total gradient that the
    Function returns, as in a plain autograd graph.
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
            stages.roots["out"] = None
        else:
            # The output root is a gradient edge, so the output stays out of
            # the saved tensors and the caller may modify it in place.
            stages.roots["out"] = torch.autograd.graph.get_gradient_edge(out)
            # The staged backward returns gradients only for the hidden
            # leaf, the boundary leaves and the stand-ins. Any other
            # trainable leaf a stage reaches would silently receive none.
            # The check validates a static structural property: walk the
            # graph only when the trainable state changed. The fingerprint
            # covers parameters, buffers, the LoRA branch and the hidden
            # input's gradient flag. Known limit: unfreezing a plain-attribute
            # tensor (neither parameter nor buffer) mid-training leaves the
            # fingerprint unchanged, so the walk is skipped and that tensor
            # silently receives no gradient.
            check_key = (
                tuple(p.requires_grad for p in parameters),
                tuple(b.requires_grad for b in attention.buffers()),
                attention.no_kda_lora,
                hidden_states.requires_grad,
            )
            if vars(attention).get("_kda_trainable_check_key") != check_key:
                allowed = {id(hidden_leaf)}
                allowed.update(id(stand_in) for stand_in in stand_ins)
                allowed.update(
                    id(leaf) for leaf in stages.leaves.values() if leaf is not None
                )
                stage_roots = [
                    edge for edge in stages.roots.values() if edge is not None
                ]
                unexpected = [
                    leaf
                    for leaf in _graph_trainable_leaves(stage_roots)
                    if id(leaf) not in allowed
                ]
                if unexpected:
                    names = _trainable_tensor_names(attention, unexpected)
                    message = (
                        "Sequence-parallel KDA attention trains parameters only; "
                        "these trainable tensors are used in the forward but "
                        "would receive no gradient: " + ", ".join(names)
                    )
                    # A sub-projection FSDP unit restores its real parameters
                    # after the stand-in swap, so the graph reaches them
                    # instead of the stand-ins. Scan the descendants only;
                    # the attention layer itself is a legal FSDP unit.
                    from torch.distributed.fsdp import FSDPModule

                    if any(
                        isinstance(module, FSDPModule)
                        for module in itertools.islice(attention.modules(), 1, None)
                    ):
                        message += (
                            ". FSDP unit granularity conflicts with the staged "
                            "KDA forward: wrap the attention layer or above, "
                            "not its sub-projections"
                        )
                    raise RuntimeError(message)
                attention._kda_trainable_check_key = check_key
        ctx.attention = attention
        phase = _checkpoint_phase()
        ctx.ac_original = phase == "original"
        # The insertion order of the leaves fixes the saved-tensor slots.
        ctx.boundary_leaf_names = tuple(stages.leaves)
        if phase is None:
            ctx.boundary_roots = stages.roots
            boundary_leaves = tuple(stages.leaves.values())
            # One saved stand-in lines up with one parameter input of the
            # Function, and the parameters themselves stay with the module.
            ctx.save_for_backward(hidden_leaf, *boundary_leaves, *stand_ins)
        else:
            # Under a non-reentrant checkpoint, saving any trainable leaf
            # or gradient edge would pin this forward's activations until
            # the output graph dies. Both checkpoint phases save the same
            # single frozen probe instead, so the region's holder slots
            # stay aligned; unpacking it in the backward triggers the
            # recompute, which stashes the fresh graph below.
            ctx.boundary_roots = None
            if phase == "original":
                # Bound the stale-stash window of a pruned backward.
                attention._kda_stash = None
            else:
                attention._kda_stash = {
                    "roots": stages.roots,
                    "leaves": stages.leaves,
                    "stand_ins": stand_ins,
                    "hidden_leaf": hidden_leaf,
                    "hidden_version": hidden_leaf._version,
                }
            # The input version at this forward distinguishes two calls of one
            # module whose shared input was rewritten in place between them: the
            # probe and the stashed leaf then share storage but were captured at
            # different versions. A .data rewrite does not bump the version and
            # stays an inherent checkpoint hazard.
            ctx._kda_probe_version = hidden_states._version
            ctx.save_for_backward(hidden_states.detach())
        # Boundary ownership moves from the stages to the Function (or, in
        # the recompute, to the module stash) and is released with its
        # saved tensors and gradient edges.
        stages.roots = {}
        stages.leaves = {}
        ctx.stages = stages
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
        # No GraphExecGroup here: each stage differentiates the recomputed
        # graph (see the class docstring), and a group of its own would
        # recompute the region once more for the other saved tensors.
        return _KDASequenceParallel._staged_backward(ctx, grad_output)

    @staticmethod
    def _staged_backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        stages = ctx.stages
        attention = ctx.attention
        # Under a non-reentrant checkpoint the saved probe unpacks here and
        # recomputes the region; the recomputed forward stashes the fresh
        # graph on the module. This is the only unpack of the saved tensors:
        # a second read would consume the probe's holder twice.
        saved = ctx.saved_tensors
        try:
            if ctx.ac_original:
                stash = attention._kda_stash
                # The probe and the stashed hidden leaf are two detaches of
                # the same recompute's layer input, so they share storage.
                # A missing or mismatched stash means the module was reused
                # inside one checkpoint region and a later call overwrote
                # (or a finished backward cleared) its graph. The version
                # check also catches an in-place rewrite of the shared input
                # between the calls, which keeps data_ptr equal but changes
                # the version captured at each forward.
                if (
                    stash is None
                    or saved[0].data_ptr() != stash["hidden_leaf"].data_ptr()
                    or ctx._kda_probe_version != stash["hidden_version"]
                ):
                    raise RuntimeError(
                        "Sequence-parallel KDA attention found a stale "
                        "recomputation stash under activation checkpointing: "
                        "the attention module was reused inside one "
                        "checkpoint region, which the staged backward does "
                        "not support. Give each layer its own module."
                    )
                hidden = stash["hidden_leaf"]
                roots = stash["roots"]
                leaves = stash["leaves"]
                stand_ins = stash["stand_ins"]
            else:
                hidden, *rest = saved
                roots = ctx.boundary_roots
                num_leaves = len(ctx.boundary_leaf_names)
                leaves = dict(zip(ctx.boundary_leaf_names, rest[:num_leaves]))
                stand_ins = rest[num_leaves:]
            # The gradient of the hidden states leads those of the
            # parameters, so one slot aligns with one input of the Function.
            accumulated: list[torch.Tensor | None] = [None] * (len(stand_ins) + 1)
            # Every stage differentiates the same hidden leaf and stand-ins;
            # build the tuple and its gradient-bearing indices once.
            banked_inputs = (hidden, *stand_ins)
            banked_wanted = [
                index
                for index, candidate in enumerate(banked_inputs)
                if candidate is not None and candidate.requires_grad
            ]
            # Under a non-reentrant checkpoint each stage is differentiated once
            # and a replay recomputes fresh stages, so free consumed stages to
            # lower peak memory. Without a checkpoint, retain the original graph
            # so an outer retain_graph replay can run the backward again.
            retain_graph = not ctx.ac_original

            def differentiate(
                stage_roots: tuple[GradientEdge | None, ...],
                grad_outputs: tuple[torch.Tensor | None, ...],
                stage_leaves: tuple[torch.Tensor | None, ...] = (),
            ) -> tuple[torch.Tensor | None, ...]:
                """Run one stage and bank the hidden and parameter gradients it yields.

                The stage reaches ``hidden`` and the stand-in of every parameter
                of the layer; those outside the stage yield ``None``. The
                gradients of ``stage_leaves`` go to the caller.
                """
                wanted = banked_wanted + [
                    len(banked_inputs) + index
                    for index, candidate in enumerate(stage_leaves)
                    if candidate is not None and candidate.requires_grad
                ]
                grads = _stage_grad(
                    stage_roots,
                    grad_outputs,
                    (*banked_inputs, *stage_leaves),
                    wanted,
                    retain_graph=retain_graph,
                )
                num_banked = len(accumulated)
                for index, grad in enumerate(grads[:num_banked]):
                    if grad is None:
                        continue
                    total = accumulated[index]
                    if total is None:
                        accumulated[index] = grad
                    else:
                        # A banked gradient is owned by this backward: no
                        # exchange sends it and no stage saves it, so the
                        # next contribution accumulates in place.
                        total.add_(grad)
                return grads[num_banked:]

            # Output projection and gated norm. One pass produces both the
            # leaf gradients and the parameter gradients. The output gate
            # then runs on the compute stream under the output exchange.
            grad_o_local, grad_gate = differentiate(
                (roots["out"],),
                (grad_output,),
                (leaves["o"], leaves["gate"]),
            )
            # Each gradient is released once the side stream or the stage
            # below has consumed it, so its buffer is reused while exchanges
            # are still in flight.
            grad_o = stages.exchange_grad("o", grad_o_local)
            del grad_o_local
            differentiate((roots["gate"],), (grad_gate,))
            del grad_gate

            # Recurrent KDA starts once its exchanged output gradient arrives.
            stages.wait_grad("o", grad_o)
            grad_q_conv, grad_k_conv, grad_v_conv, grad_g, grad_beta = differentiate(
                (roots["o"],),
                (grad_o,),
                (
                    leaves["q_conv"],
                    leaves["k_conv"],
                    leaves["v_conv"],
                    leaves["g"],
                    leaves["beta"],
                ),
            )
            del grad_o

            # The gate gradients leave before the convolution backward, which
            # runs under them.
            grad_g = stages.exchange_grad("g", grad_g)
            grad_beta = stages.exchange_grad("beta", grad_beta)
            # Each convolution backward runs on its own so its input gradient
            # leaves while the other convolutions still compute.
            input_grads = {}
            for name, grad_conv in zip(
                ("q", "k", "v"), (grad_q_conv, grad_k_conv, grad_v_conv)
            ):
                (grad_input,) = differentiate(
                    (roots[f"{name}_conv"],), (grad_conv,), (leaves[name],)
                )
                input_grads[name] = stages.exchange_grad(name, grad_input)
            del grad_q_conv, grad_k_conv, grad_v_conv, grad_conv, grad_input

            # Input-side projections. Each waits only for its own exchange.
            stages.wait_grad("g", grad_g)
            stages.wait_grad("beta", grad_beta)
            differentiate((roots["g"], roots["beta"]), (grad_g, grad_beta))
            del grad_g, grad_beta
            for name in ("q", "k", "v"):
                stages.wait_grad(name, input_grads[name])
                differentiate((roots[name],), (input_grads[name],))
                del input_grads[name]

            return (None, None, None, None, None, *accumulated)
        finally:
            if ctx.ac_original:
                attention._kda_stash = None
