from types import SimpleNamespace
from unittest import mock

import pytest

from third_party.imaginaire.utils.callback import Callback, CallBackGroup


def _group(callbacks):
    config = SimpleNamespace(trainer=SimpleNamespace(callbacks={
        str(i): {"_target_": "test.Callback"} for i in range(len(callbacks))
    }))
    with mock.patch("third_party.imaginaire.utils.callback.instantiate", side_effect=callbacks):
        return CallBackGroup(config, trainer=None)


def test_dispatch_preserves_order_inherited_overrides_and_arguments():
    calls = []

    class Recorder(Callback):
        def on_after_forward(self, iteration=0):
            calls.append((self, iteration))

    class Inherited(Recorder):
        pass

    first, second = Recorder(), Inherited()
    group = _group([Callback(), first, Callback(), second])
    handler = group.on_after_forward
    group.on_after_forward(iteration=5)
    group.on_after_forward(6)
    assert group.on_after_forward is handler
    assert calls == [(first, 5), (second, 5), (first, 6), (second, 6)]


def test_dispatch_skips_base_noops():
    with mock.patch.object(Callback, "on_after_forward", autospec=True) as base:
        group = _group([Callback(), Callback()])
        group.on_after_forward(iteration=1)
        group.on_after_forward(iteration=2)
    base.assert_not_called()


def test_dispatch_propagates_callback_failure():
    class Failing(Callback):
        def on_after_forward(self, iteration=0):
            raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        _group([Failing()]).on_after_forward()


def test_dispatch_rejects_missing_and_non_callable_events():
    class Invalid(Callback):
        on_after_forward = None

    group = _group([Invalid()])
    with pytest.raises(TypeError, match="not callable"):
        group.on_after_forward()
    with pytest.raises(AttributeError):
        group.missing_event()
    with pytest.raises(AttributeError):
        getattr(group, "_missing")
