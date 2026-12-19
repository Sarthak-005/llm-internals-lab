import torch
import pytest
from src.extractor import validate, similarities


def test_checks():
    a = torch.eye(2).repeat(28, 1, 12, 1, 1)
    h = torch.ones(29, 1, 2, 1536)
    validate(a, h, 1, 2)
    with pytest.raises(ValueError, match="shape"):
        validate(a[:-1], h, 1, 2)
    a[0, 0, 0, 0] = torch.tensor([0., 1.])
    with pytest.raises(ValueError, match="causal"):
        validate(a, h, 1, 2)
    a[0, 0, 0, 0] = 0
    with pytest.raises(ValueError, match="sum"):
        validate(a, h, 1, 2)


def test_final_token():
    h = torch.ones(29, 3, 2, 8)
    h[:, 1, -1] *= -1
    torch.testing.assert_close(similarities(h), torch.tensor([[-1., 1.]]).repeat(29, 1))
