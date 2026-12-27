"""Cycle statistics preserve phase counts, mixed dtypes and callback ownership."""

import torch

from method.training.trainer import _ScalarMetrics


def test_phase_means_match_scalar_reference_without_mutating_outputs():
    accumulator = _ScalarMetrics()
    reference = {}
    outputs = []
    for step in range(9):
        phase = "D" if step < 6 else "G"
        values = {
            phase: torch.tensor(float(step), dtype=torch.bfloat16, requires_grad=True),
            "shared": torch.tensor([step / 3], dtype=torch.float64),
            "vector": torch.ones(2),
            "metadata": step,
        }
        if step % 2:
            values["intermittent"] = torch.tensor([[step * 0.1]])
        outputs.append((values, {k: v.clone() for k, v in values.items() if torch.is_tensor(v)}))
        accumulator.add(values)
        for key, value in values.items():
            if torch.is_tensor(value) and value.numel() == 1:
                total, count = reference.get(key, (0, 0))
                reference[key] = (total + value.detach().float(), count + 1)
    means = accumulator.mean()
    torch.testing.assert_close(means, {k: v / n for k, (v, n) in reference.items()}, rtol=0, atol=0)
    for values, saved in outputs:
        for key, value in saved.items():
            torch.testing.assert_close(values[key], value, rtol=0, atol=0)
    assert all(not v.requires_grad for v in means.values())
    saved = {k: v.clone() for k, v in means.items()}
    accumulator.add({"shared": torch.tensor([100.0])})
    torch.testing.assert_close(means, saved, rtol=0, atol=0)


def test_empty_metrics_and_scalar_shape_changes():
    accumulator = _ScalarMetrics()
    assert accumulator.mean() == {}
    accumulator.add({"value": torch.tensor(1.0)})
    accumulator.add({"value": torch.tensor([[3.0]])})
    torch.testing.assert_close(accumulator.mean()["value"], torch.tensor([[2.0]]))
