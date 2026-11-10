"""An encoder trained from SSL on grammar labels alone (docs/LINGUISTIC_CLASSIFIERS.md §7): the head, the masked loss, the
per-fold supervision and the fixed rule. scripts/train_grammar_encoder.py runs it."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from bit_experiments import linguistic as li


class GrammarHead(nn.Module):
    """One attention pool per label over the encoder's tokens: a label can rest on a single word's tokens."""

    def __init__(self, d: int, n_labels: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.attention = nn.Linear(d, n_labels)
        self.score = nn.Linear(d, n_labels)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """h [B, P, d], mask [B, P] (True = a real token) -> logits [B, n_labels]."""
        z = self.drop(self.norm(h))
        a = self.attention(z).masked_fill(~mask[..., None], float("-inf")).softmax(1)
        return (a * self.score(z).masked_fill(~mask[..., None], 0.0)).sum(1)


def masked_bce(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    """Mean BCE over supervised entries, class-balanced per label by pos_weight."""
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def grammar_labels(sentences: list[str], cfg: dict, names: list[str]) -> list[li.Label]:
    made = {"negation": li.negation_label(sentences, cfg["negation"]),
            "question": li.question_label(sentences, cfg["question"]),
            "past_vs_present": li.tense_label(sentences, cfg["tense"])}
    return [made[n] for n in names]


def supervision(labels: list[li.Label], train_mask: np.ndarray, fold: int | None) -> tuple[np.ndarray, np.ndarray]:
    """(y [N, L], mask [N, L]) over all trials: mask says which labels a train trial may teach. fold None: every labelled
    trial; fold k: only that fold's markers, so the other fold's words never teach their label."""
    y = np.stack([np.maximum(lab.y, 0) for lab in labels], 1).astype(np.float32)
    mask = np.zeros(y.shape, bool)
    for j, lab in enumerate(labels):
        use = lab.y >= 0
        if fold is not None:
            use = li.fold_mask(lab, li.trial_folds(lab, li.marker_folds(lab, train_mask & (lab.y >= 0))), fold)
        mask[:, j] = use & train_mask
    return y, mask


def evaluation_masks(labels: list[li.Label], train_mask: np.ndarray, fold: int | None) -> np.ndarray:
    """[N, L]: the trials a run may be scored on, per label: all labelled ones, or the held-out fold's."""
    out = np.zeros((len(labels[0].y), len(labels)), bool)
    for j, lab in enumerate(labels):
        out[:, j] = lab.y >= 0
        if fold is not None:
            tf = li.trial_folds(lab, li.marker_folds(lab, train_mask & (lab.y >= 0)))
            out[:, j] = li.fold_mask(lab, tf, 1 - fold)
    return out


def tally(score: np.ndarray, lab: li.Label, use: np.ndarray, meta: dict, tol: int) -> dict:
    """Matched AUC on `use`, with wins and pairs per block for the bootstrap."""
    y = np.where(use, lab.y, -1)
    p, n = li.matched_pairs(y, meta["block"], meta["n_words"], tol)
    wins = li.pair_wins(score, p, n)
    tw, tp = li.block_tally(wins, meta["block"][p], meta["blocks"])
    return {"auc": float(wins.mean()) if len(wins) else float("nan"), "n_pairs": int(len(wins)), "wins": tw.tolist(),
            "pairs": tp.tolist()}


def apply_rule(runs: dict, transcript: dict, frozen: dict, cfg: dict, n_boot: int, seed: int) -> dict:
    """runs: {"all", "fold0", "fold1": summary}. transcript: results/linguistic/text_only_control.json. frozen: {name:
    fit_representation output}. Applies docs/LINGUISTIC_CLASSIFIERS.md §7."""
    rule = cfg["rule"]
    floor_ok = runs["all"]["val"]["question"]["auc"] >= rule["question_val_floor"]
    first = runs["fold0"]["test"][cfg["labels"][0]]
    weights = li.block_weights(len(first["wins"]), n_boot, seed)
    out = {"training_check": bool(floor_ok), "labels": {}}
    for name in cfg["labels"]:
        wins = np.array(runs["fold0"]["test"][name]["wins"]) + np.array(runs["fold1"]["test"][name]["wins"])
        pairs = np.array(runs["fold0"]["test"][name]["pairs"]) + np.array(runs["fold1"]["test"][name]["pairs"])
        boot = li.boot_auc(wins, pairs, weights)
        bar = max(rule["null_auc"], transcript[name]["words"]["lowo"], transcript[name]["phonemes"]["lowo"])
        ci = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
        row = {"plain_test": runs["all"]["test"][name]["auc"], "lowo": float(wins.sum() / max(pairs.sum(), 1)), "lowo_ci": ci,
               "n_pairs": int(pairs.sum()), "bar": float(bar), "passed": bool(floor_ok and ci[0] > bar), "vs_frozen": {}}
        for rep, res in frozen.items():
            other = li.boot_auc(np.array(res[name]["lowo"]["wins"]), np.array(res[name]["lowo"]["pairs"]), weights)
            row["vs_frozen"][rep] = {"frozen": res[name]["lowo"]["auc"],
                                     "difference_ci": [float(x) for x in np.percentile(boot - other, [2.5, 97.5])]}
        out["labels"][name] = row
    out["passed"] = [n for n, r in out["labels"].items() if r["passed"]]
    out["decision"] = "failed_run" if not floor_ok else "grammar_target" if out["passed"] else "stop_linguistic_target"
    return out
