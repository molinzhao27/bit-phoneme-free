import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bit_experiments.mechinterp_patch import Patcher  # noqa: E402

D, T = 6, 10


class Block(torch.nn.Module):
    """h + tanh(W h + U * causal mean of h): moves information to later positions (mix) or not (pointwise)."""

    def __init__(self, seed, mix, tuple_out):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.nn.Parameter(torch.randn(D, D, generator=g) / D ** 0.5)
        self.u = torch.nn.Parameter(torch.randn(D, D, generator=g) / D ** 0.5)
        self.mix, self.tuple_out = mix, tuple_out

    def forward(self, hidden_states, scale=1.0):
        h = hidden_states
        ctx = torch.cumsum(h, 1) / torch.arange(1, h.shape[1] + 1)[None, :, None] if self.mix else 0 * h
        out = h + scale * torch.tanh(h @ self.w + ctx @ self.u)
        return (out, None) if self.tuple_out else out


class Stack(torch.nn.Module):
    def __init__(self, n=4, mix=True, tuple_out=False, kwargs_call=False):
        super().__init__()
        self.layers = torch.nn.ModuleList(Block(i, mix, tuple_out) for i in range(n))
        self.kwargs_call = kwargs_call

    def forward(self, x):
        h = x
        for layer in self.layers:
            out = layer(hidden_states=h, scale=1.0) if self.kwargs_call else layer(h, scale=1.0)
            h = out[0] if isinstance(out, tuple) else out
        return h

    def states(self, x):
        """Residual stream at every patch point (0 = input, i = output of layer i - 1)."""
        hs, h = [x], x
        for layer in self.layers:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
            hs.append(h)
        return hs


@pytest.mark.parametrize("tuple_out,kwargs_call", [(False, False), (True, False), (False, True), (True, True)])
def test_self_swap_is_a_no_op_and_restore_at_input_undoes_a_transplant(tuple_out, kwargs_call):
    torch.manual_seed(0)
    m = Stack(tuple_out=tuple_out, kwargs_call=kwargs_call)
    x = torch.randn(1, T, D)
    donor = torch.randn(1, T, D)
    span = torch.arange(3, 6)
    hs = m.states(x)
    p = Patcher(m.layers)
    with torch.no_grad():
        clean = m(x)
        for point in range(len(m.layers) + 1):  # swapping in the row's own residuals changes nothing
            p.clear()
            p.set(point, 1, span, hs[point][0, span])
            out = m(x.expand(2, -1, -1).clone())
            assert torch.allclose(out[1], clean[0], atol=1e-6)
        xt = x.clone().expand(2, -1, -1).clone()
        xt[1, span] = donor[0, span]
        p.clear()
        p.set(0, 1, span)  # restore the span at the input from row 0: exactly the clean forward
        out = m(xt)
        assert torch.allclose(out[1], out[0])
        p.clear()
        p.set(len(m.layers), 1, torch.arange(T))  # restore everything at the output: clean output
        assert torch.allclose(m(xt)[1], clean[0], atol=1e-6)
    p.remove()
    with torch.no_grad():
        assert torch.allclose(m(xt)[1], m(xt[1:])[0])  # hooks removed: nothing patched


def test_restore_decomposition_tracks_where_information_went():
    torch.manual_seed(1)
    x = torch.randn(1, T, D)
    xt = x.expand(2, -1, -1).clone()
    span, other = torch.arange(2, 4), torch.tensor([0, 1, 4, 5, 6, 7, 8, 9])
    xt[1, span] = torch.randn(len(span), D)
    for mix in (False, True):
        m = Stack(mix=mix)
        p = Patcher(m.layers)
        with torch.no_grad():
            p.set(2, 1, span)  # restore the span after two layers
            out = m(xt)
            p.clear()
            p.set(2, 1, other)  # restore the other positions after two layers
            out_other = m(xt)
        p.remove()
        if not mix:  # pointwise: nothing leaves the span, so restoring it is a full recovery and the rest is a no-op
            assert torch.allclose(out[1], out[0], atol=1e-6)
            with torch.no_grad():
                assert torch.allclose(out_other[1], m(xt[1:])[0], atol=1e-6)
        else:  # causal mixing: the transplant reached later positions before layer 2, so the span alone isn't enough
            assert not torch.allclose(out[1, 4:], out[0, 4:], atol=1e-4)
            assert torch.allclose(out[1, :2], out[0, :2])  # earlier positions never saw the transplant


def test_row_zero_is_protected_and_lengths_checked():
    m = Stack()
    p = Patcher(m.layers)
    with pytest.raises(ValueError):
        p.set(1, 0, torch.arange(2))
    with pytest.raises(ValueError):
        p.set(1, 1, torch.arange(2), torch.zeros(3, D))
    p.remove()
