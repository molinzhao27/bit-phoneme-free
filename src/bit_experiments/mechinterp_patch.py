"""Residual-stream patching for the layer-wise sweep (docs/MECH_INTERP.md §6e, Part P).

Patch points follow scripts/mechinterp_llm_pilot.Capture: point 0 is the input of decoder layer 0 (the LLM's input
embeddings), point i >= 1 the output of layer i - 1 (= the input of layer i); point n_layers is the last layer's
output. An op writes, at one point, into one batch row at the given sequence positions, either fixed values (a donor's
stored residuals) or the same positions of row 0 at that point (row 0 is the clean forward, never patched, so this
restores the clean residual inside the same forward).
"""

from __future__ import annotations

import torch


class Patcher:
    def __init__(self, layers):
        self.ops: dict[int, list] = {}
        self.hooks = [layers[0].register_forward_pre_hook(self._pre, with_kwargs=True)]
        for i, layer in enumerate(layers):
            self.hooks.append(layer.register_forward_hook(lambda m, a, o, i=i: self._post(i + 1, o)))

    def set(self, point: int, row: int, pos: torch.Tensor, value: torch.Tensor | None = None) -> None:
        """At `point`, row `row`, sequence positions `pos`: `value` [len(pos), d], or None = row 0's values there."""
        if row == 0:
            raise ValueError("row 0 is the clean reference and is never patched")
        if value is not None and value.shape[0] != len(pos):
            raise ValueError(f"{value.shape[0]} values for {len(pos)} positions")
        self.ops.setdefault(point, []).append((row, pos, value))

    def clear(self) -> None:
        self.ops = {}

    def _apply(self, point: int, h: torch.Tensor):
        ops = self.ops.get(point)
        if not ops:
            return None
        h = h.clone()
        for row, pos, val in ops:
            p = pos.to(h.device)
            h[row, p] = h[0, p] if val is None else val.to(h.device, h.dtype)
        return h

    def _pre(self, module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        new = self._apply(0, h)
        if new is None:
            return None
        if args:
            return (new,) + tuple(args[1:]), kwargs
        return args, dict(kwargs, hidden_states=new)

    def _post(self, point: int, out):
        h = out[0] if isinstance(out, tuple) else out
        new = self._apply(point, h)
        if new is None:
            return None
        return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new

    def remove(self) -> None:
        for h in self.hooks:
            h.remove()
