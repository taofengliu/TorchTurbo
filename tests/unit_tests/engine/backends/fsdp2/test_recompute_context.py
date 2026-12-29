"""The backend's recompute context must survive repeated recomputation."""

from contextlib import contextmanager

import pytest

from torchturbo.engine.backends.fsdp2.backend import _ReentrantRecomputeContext


def test_reentrant_recompute_context_reenters_and_nests():
    """Each entry builds a fresh context; exits unwind in LIFO order.

    torch enters the recompute context object once per recomputation of a
    checkpoint frame; a ``@contextmanager`` result is single-use, so the
    wrapper must call the factory again on every entry.
    """
    events = []
    enters = []

    @contextmanager
    def traced():
        tag = len(enters)
        enters.append(tag)
        events.append(f"enter{tag}")
        try:
            yield
        finally:
            events.append(f"exit{tag}")

    context = _ReentrantRecomputeContext(traced)
    with context:
        pass
    with context:
        with context:
            pass
    assert events == [
        "enter0", "exit0", "enter1", "enter2", "exit2", "exit1",
    ]
    assert context._entered == []


def test_reentrant_recompute_context_failed_enter_leaks_nothing():
    """A failed __enter__ never runs __exit__, so it must not push an entry."""

    @contextmanager
    def failing():
        raise ValueError("enter failed")
        yield

    context = _ReentrantRecomputeContext(failing)
    with pytest.raises(ValueError, match="enter failed"):
        context.__enter__()
    assert context._entered == []

    @contextmanager
    def inner_fails():
        yield
        raise RuntimeError("exit failed")

    context = _ReentrantRecomputeContext(inner_fails)
    with pytest.raises(RuntimeError, match="exit failed"):
        with context:
            pass
    assert context._entered == []