import numpy as np
import pytest
import torch

from src.lab import compare, metrics, read_pairs


def test_uniform_causal():
    a = torch.ones(1, 1, 4, 4).tril()
    m = metrics(a / a.sum(-1, keepdim=True))[0, 0]
    assert m[-1].item() == pytest.approx(1.)
    assert m[1].item() == pytest.approx((1/2 + 1/3 + 1/4)/3)


def test_previous_only():
    a = torch.eye(4).roll(-1, dims=1)
    a[0] = torch.tensor([1., 0., 0., 0.])
    m = metrics(a[None, None])[0, 0]
    torch.testing.assert_close(m, torch.tensor([1/3, 1., 0., 0., 0.]))


def test_probe_and_similarity():
    vectors = torch.eye(2).repeat(4, 1)
    x = torch.stack([torch.ones_like(vectors), vectors], dim=1)
    r = compare(x)
    np.testing.assert_allclose(r[:, 3:], [[0, .5], [1, 1]])


def test_pairs(tmp_path):
    assert read_pairs("examples.csv")
    path = tmp_path / "bad.csv"
    path.write_text("word,sense_a,sense_b,prompt_a,prompt_b\nbat,a,b,a bat,a ball\n")
    with pytest.raises(ValueError, match="End both"):
        read_pairs(path)
