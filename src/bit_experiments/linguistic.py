"""Linguistic labels and small classifiers on frozen encoders (docs/LINGUISTIC_CLASSIFIERS.md). numpy only.

A label is a rule on the transcript: each trial is positive (1), negative (0) or left out (-1), and carries its marker
words, the words the rule fired on. Two readouts per label:
- plain: fit on train trials, score test trials;
- leave-words-out: markers are split into two folds. Fit on fold A's trials, score fold B's, and the other way round.
  A classifier that only knows word identity (or its sounds) has nothing to carry to words it never saw. It can still
  score above 0.5, because it knows the negatives' words and not the held-out ones. Random word groups get the same
  lift, so a label is read against them (pseudo_categories), not against 0.5.

Scores go through a matched AUC: positive and negative trials are compared only inside one recording block and at
nearly the same word count. T15's blocks each hold one corpus, so a block-wide difference can't pass for a linguistic
one, and neither can sentence length. Features are block-centred, with length and duration regressed out, for the same
reason.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIL = 40


@dataclass
class Label:
    name: str
    level: str                 # grammar, sentiment, category, sound, pseudo
    y: np.ndarray              # 1, 0, or -1 (left out)
    markers: list[tuple[str, ...]]   # per trial: the words the rule fired on (either class)
    two_sided: bool = False    # negatives have markers too (past vs present, positive vs negative)


def words(sentence: str) -> list[str]:
    return sentence.split()


def negation_label(sentences: list[str], negators: list[str]) -> Label:
    neg = set(negators)
    marks = [tuple(sorted(set(words(s)) & neg)) for s in sentences]
    return Label("negation", "grammar", np.array([int(bool(m)) for m in marks]), marks)


def is_question(sentence: str, q: dict) -> bool | None:
    """True for a question, False for a statement, None for a sentence that opens like one but needn't be."""
    w = words(sentence)
    if not w:
        return None
    nxt = w[1] if len(w) > 1 else ""
    if w[0] in q["wh_contracted"]:
        return True
    if w[0] in q["wh"]:
        return True if nxt in q["wh_next"] else None
    if w[0] in q["aux"]:
        allowed = q["pronouns"] if w[0] in q["imperative_aux"] else q["aux_next"]   # "do it", "have a seat"
        return True if nxt in allowed else None
    return False


def question_label(sentences: list[str], q: dict) -> Label:
    verdict = [is_question(s, q) for s in sentences]
    y = np.array([-1 if v is None else int(v) for v in verdict])
    marks = [(words(s)[0],) if v else () for s, v in zip(sentences, verdict)]
    return Label("question", "grammar", y, marks)


def tense_label(sentences: list[str], t: dict) -> Label:
    past, present, block = set(t["past"]), set(t["present"]), set(t["blockers"])
    y, marks = [], []
    for s in sentences:
        w = set(words(s))
        a, b = w & past, w & present
        keep = bool(a) != bool(b) and not (w & block)
        y.append((1 if a else 0) if keep else -1)
        marks.append(tuple(sorted(a | b)) if keep else ())
    return Label("past_vs_present", "grammar", np.array(y), marks, two_sided=True)


def sentiment_label(sentences: list[str], s_cfg: dict, negators: list[str]) -> Label:
    pos, neg, nots = set(s_cfg["positive"]), set(s_cfg["negative"]), set(negators)
    y, marks = [], []
    for s in sentences:
        w = set(words(s))
        a, b = w & pos, w & neg
        keep = bool(a) != bool(b) and not (w & nots)
        y.append((1 if a else 0) if keep else -1)
        marks.append(tuple(sorted(a | b)) if keep else ())
    return Label("positive_vs_negative", "sentiment", np.array(y), marks, two_sided=True)


def word_set_label(name: str, level: str, sentences: list[str], members) -> Label:
    members = set(members)
    marks = [tuple(sorted(set(words(s)) & members)) for s in sentences]
    return Label(name, level, np.array([int(bool(m)) for m in marks]), marks)


def word_phonemes(sentences: list[str], phonemes: list) -> dict[str, set[int]]:
    """word -> its phoneme ids, from sentences' phoneme sequences (SIL closes each word). A sentence whose word count
    differs from its SIL count is skipped."""
    out: dict[str, set[int]] = {}
    for s, seq in zip(sentences, phonemes):
        w, chunks, cur = words(s), [], []
        for p in seq:
            if int(p) == SIL:
                chunks.append(cur)
                cur = []
            else:
                cur.append(int(p))
        if cur:
            chunks.append(cur)
        if len(chunks) != len(w):
            continue
        for a, b in zip(w, chunks):
            out.setdefault(a, set()).update(b)
    return out


def choose_phonemes(sentences: list[str], lexicon: dict, n: int, target_rate: float, exclude=()) -> list[int]:
    """The n phonemes whose share of sentences holding them is nearest target_rate."""
    ids = sorted({p for v in lexicon.values() for p in v} - set(exclude))
    rate = {}
    for p in ids:
        mem = {w for w, v in lexicon.items() if p in v}
        rate[p] = np.mean([bool(set(words(s)) & mem) for s in sentences])
    return sorted(ids, key=lambda p: (abs(rate[p] - target_rate), p))[:n]


def pseudo_categories(sentences: list[str], taken, n: int, min_count: int, size: int, stopwords, seed: int) -> list[list[str]]:
    """Random groups of content words outside `taken`: no shared meaning, so leave-words-out should find nothing."""
    counts: dict[str, int] = {}
    for s in sentences:
        for w in words(s):
            counts[w] = counts.get(w, 0) + 1
    pool = sorted(w for w, c in counts.items() if c >= min_count and w not in set(taken) and w not in set(stopwords))
    if len(pool) < size:
        raise ValueError(f"{len(pool)} eligible words for groups of {size}")
    rng = np.random.default_rng(seed)
    return [[pool[j] for j in rng.choice(len(pool), size, replace=False)] for _ in range(n)]


def build_labels(sentences: list[str], cfg: dict, train_sentences: list[str], lexicon: dict) -> list[Label]:
    """Every label over `sentences` (all splits in order). Groups that depend on counts come from train only."""
    out = [negation_label(sentences, cfg["negation"]), question_label(sentences, cfg["question"]),
           tense_label(sentences, cfg["tense"]), sentiment_label(sentences, cfg["sentiment"], cfg["negation"])]
    taken: set[str] = set()
    for name, members in cfg["categories"].items():
        out.append(word_set_label(name, "category", sentences, members))
        taken |= set(members)
    pc = cfg["phoneme_labels"]
    for p in choose_phonemes(train_sentences, lexicon, pc["n"], pc["target_rate"], pc["exclude"]):
        out.append(word_set_label(f"phoneme_{p}", "sound", sentences, [w for w, v in lexicon.items() if p in v]))
    stop = set(cfg["negation"]) | set(cfg["question"]["wh"]) | set(cfg["question"]["aux"]) | set(cfg["question"]["aux_next"])
    stop |= set(cfg["tense"]["past"]) | set(cfg["tense"]["present"]) | set(cfg["tense"]["blockers"])
    stop |= set(cfg["sentiment"]["positive"]) | set(cfg["sentiment"]["negative"])
    pp = cfg["pseudo_categories"]
    for i, group in enumerate(pseudo_categories(train_sentences, taken, pp["n"], pp["min_word_count"], pp["size_words"],
                                                stop, cfg["seed"])):
        out.append(word_set_label(f"pseudo_{i}", "pseudo", sentences, group))
    return out


def marker_folds(label: Label, train_mask: np.ndarray) -> dict[str, int]:
    """Each marker to fold 0 or 1, heaviest first onto the lighter fold, so the folds hold similar train-trial counts."""
    counts: dict[str, int] = {}
    for j in np.flatnonzero(train_mask):
        for m in label.markers[j]:
            counts[m] = counts.get(m, 0) + 1
    for marks in label.markers:
        for m in marks:
            counts.setdefault(m, 0)
    load = [0, 0]
    fold = {}
    for m, c in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        k = int(load[1] < load[0])
        fold[m] = k
        load[k] += c
    return fold


def trial_folds(label: Label, fold: dict[str, int]) -> np.ndarray:
    """Per trial: its markers' fold, or -1 if they span both. A trial with no markers gets -2 (it's in both folds)."""
    out = np.full(len(label.y), -2)
    for j, marks in enumerate(label.markers):
        if marks:
            ks = {fold[m] for m in marks}
            out[j] = ks.pop() if len(ks) == 1 else -1
    return out


def fold_mask(label: Label, trial_fold: np.ndarray, k: int) -> np.ndarray:
    """Trials usable for fold k: positives of the fold, and negatives of the fold or without markers."""
    use = label.y >= 0
    return use & ((trial_fold == k) | ((trial_fold == -2) & (label.y == 0)))


# ---------------------------------------------------------------- matched AUC

def matched_pairs(y: np.ndarray, block: np.ndarray, n_words: np.ndarray, tol: int) -> tuple[np.ndarray, np.ndarray]:
    """(positive index, negative index) for every pair in one block with word counts within tol."""
    ii, jj = [], []
    for b in np.unique(block):
        pos = np.flatnonzero((block == b) & (y == 1))
        neg = np.flatnonzero((block == b) & (y == 0))
        if len(pos) and len(neg):
            near = np.abs(n_words[pos][:, None] - n_words[neg][None, :]) <= tol
            p, n = np.nonzero(near)
            ii.append(pos[p])
            jj.append(neg[n])
    if not ii:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(ii), np.concatenate(jj)


def pair_wins(score: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    return (score[pos] > score[neg]).astype(float) + 0.5 * (score[pos] == score[neg])


def matched_auc(score: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> float:
    return float(pair_wins(score, pos, neg).mean()) if len(pos) else float("nan")


def block_tally(wins: np.ndarray, pair_block: np.ndarray, blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wins and pairs per block, in the order of `blocks`."""
    index = np.searchsorted(blocks, pair_block)
    return np.bincount(index, wins, len(blocks)), np.bincount(index, minlength=len(blocks)).astype(float)


def block_weights(n_blocks: int, n_boot: int, seed: int) -> np.ndarray:
    """[n_boot, n_blocks] resample counts, the same for every representation given the same seed."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), size=n_boot).astype(float)


def boot_auc(wins: np.ndarray, pairs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return (weights @ wins) / np.maximum(weights @ pairs, 1e-12)


# ---------------------------------------------------------------- features and the classifier

def block_centre(x: np.ndarray, block: np.ndarray) -> np.ndarray:
    """Subtract each block's mean feature vector, from unlabelled features."""
    out = x.astype(np.float64).copy()
    for b in np.unique(block):
        m = block == b
        out[m] -= out[m].mean(0)
    return out


def residualise(x: np.ndarray, covariates: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """x minus its linear fit on the covariates (sentence length, duration), fitted on fit_mask. Matching alone leaves
    the one-word differences a tolerance allows, and a label can sit exactly on those."""
    c = np.column_stack([np.ones(len(x)), covariates])
    beta = np.linalg.lstsq(c[fit_mask], x[fit_mask], rcond=None)[0]
    return x - c @ beta


def fit_pca(x: np.ndarray, dim: int) -> dict:
    """Whitening PCA on train features."""
    mean = x.mean(0)
    u, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    dim = min(dim, int((s > s[0] * 1e-8).sum()))
    return {"mean": mean, "components": vt[:dim], "scale": s[:dim] / np.sqrt(max(len(x) - 1, 1))}


def apply_pca(pca: dict, x: np.ndarray) -> np.ndarray:
    return ((x - pca["mean"]) @ pca["components"].T) / pca["scale"]


def fit_ridge(x: np.ndarray, y: np.ndarray, l2: float) -> tuple[np.ndarray, float]:
    """Class-balanced ridge classifier in closed form: (weights, intercept). No iterations, so nothing to converge."""
    w = np.where(y == 1, 0.5 / max((y == 1).sum(), 1), 0.5 / max((y == 0).sum(), 1)) * len(y)
    t = np.where(y == 1, 1.0, -1.0)
    mx = (w[:, None] * x).sum(0) / w.sum()
    mt = (w * t).sum() / w.sum()
    z = x - mx
    a = (z * w[:, None]).T @ z + l2 * np.eye(x.shape[1])
    b = (z * w[:, None]).T @ (t - mt)
    beta = np.linalg.solve(a, b)
    return beta, float(mt - mx @ beta)


def fit_select(x_tr, y_tr, x_va, va_pairs, grid) -> tuple[np.ndarray, float, float]:
    """The ridge with the best matched AUC on val: (weights, intercept, l2). Ties go to the stronger penalty."""
    best = None
    for l2 in sorted(grid, reverse=True):
        beta, c = fit_ridge(x_tr, y_tr, l2)
        auc = matched_auc(x_va @ beta + c, *va_pairs)
        if best is None or (np.isfinite(auc) and auc > best[0]):
            best = (auc, beta, c, l2)
    return best[1], best[2], best[3]


# ---------------------------------------------------------------- one representation, all labels

def _readout(z, lab, train, test, meta, grid, tol) -> dict:
    """Fit on train & y >= 0 for each (train mask, (test mask, val mask)) pair; pool the test pairs."""
    y, block, n_words = lab.y, meta["block"], meta["n_words"]
    wins, pair_block, l2s = [], [], []
    for tr_mask, ev_mask in zip(train, test):
        use = tr_mask & (y >= 0)
        if (y[use] == 1).sum() < 2 or (y[use] == 0).sum() < 2:
            continue
        ev = ev_mask[0]
        va_pairs = matched_pairs(np.where(ev_mask[1], y, -1), block, n_words, tol)
        beta, c, l2 = fit_select(z[use], y[use], z, va_pairs, grid)
        p, n = matched_pairs(np.where(ev, y, -1), block, n_words, tol)
        wins.append(pair_wins(z @ beta + c, p, n))
        pair_block.append(block[p])
        l2s.append(l2)
    if not wins:
        return {"auc": float("nan"), "n_pairs": 0}
    w, b = np.concatenate(wins), np.concatenate(pair_block)
    tw, tp = block_tally(w, b, meta["blocks"])
    return {"auc": float(w.mean()) if len(w) else float("nan"), "n_pairs": int(len(w)), "l2": l2s, "wins": tw.tolist(),
            "pairs": tp.tolist()}


def fit_representation(x: np.ndarray, labels: list[Label], meta: dict, cfg: dict) -> dict:
    """meta: split, block, n_words, unseen, covariates (arrays over all trials), blocks (sorted test blocks). Evaluated
    on test (and val for the penalty) sentences absent from train, which an encoder may have memorised."""
    split, unseen = meta["split"], meta["unseen"]
    tr, va, te = split == "train", (split == "val") & unseen, (split == "test") & unseen
    grid, tol = cfg["classifier"]["l2_grid"], cfg["matching"]["word_tolerance"]
    z = residualise(block_centre(x, meta["block"]), block_centre(meta["covariates"], meta["block"]), tr)
    pca = fit_pca(z[tr], cfg["classifier"]["pca_dim"])
    z = apply_pca(pca, z)
    out = {}
    for lab in labels:
        plain = _readout(z, lab, [tr], [(te, va)], meta, grid, tol)
        fold = marker_folds(lab, tr & (lab.y >= 0))
        tf = trial_folds(lab, fold)
        masks = [fold_mask(lab, tf, k) for k in (0, 1)]
        lowo = _readout(z, lab, [tr & masks[0], tr & masks[1]],
                        [(te & masks[1], va & masks[1]), (te & masks[0], va & masks[0])], meta, grid, tol)
        out[lab.name] = {"level": lab.level, "n_pos": int((lab.y[te] == 1).sum()), "n_neg": int((lab.y[te] == 0).sum()),
                         "plain": plain, "lowo": lowo}
    return out


# ---------------------------------------------------------------- the report

def _tested(entry: dict, readout: str, ev: dict) -> bool:
    return (entry["n_pos"] >= ev["min_positive"] and entry["n_neg"] >= ev["min_positive"]
            and entry[readout]["n_pairs"] >= ev["min_pairs"])


def _boot(entry: dict, readout: str, weights: np.ndarray) -> np.ndarray:
    return boot_auc(np.array(entry[readout]["wins"]), np.array(entry[readout]["pairs"]), weights)


def _ci(v: np.ndarray) -> list[float]:
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def summarise(results: dict, cfg: dict) -> dict:
    """results: {"source/rep": fit_representation output}. Applies the rule fixed in docs/LINGUISTIC_CLASSIFIERS.md §3."""
    ev = cfg["evaluation"]
    reps = list(results)
    first = results[reps[0]]
    n_blocks = len(next(e["plain"]["wins"] for e in first.values() if "wins" in e["plain"]))
    weights = block_weights(n_blocks, ev["n_boot"], cfg["seed"])
    table: dict = {}
    for rep in reps:
        table[rep] = {}
        for name, e in results[rep].items():
            row = {"level": e["level"], "n_pos": e["n_pos"], "n_neg": e["n_neg"]}
            for r in ("plain", "lowo"):
                ok = _tested(e, r, ev)
                row[r] = {"auc": e[r]["auc"], "n_pairs": e[r]["n_pairs"], "tested": ok,
                          "ci": _ci(_boot(e, r, weights)) if ok else None}
            table[rep][name] = row
    pseudo_p95 = {rep: float(np.percentile([v["lowo"]["auc"] for v in rows.values()
                                            if v["level"] == "pseudo" and v["lowo"]["tested"]] or [np.nan], 95))
                  for rep, rows in table.items()}
    pairs_out: dict = {}
    for lab, (control, erased) in cfg["pairs"].items():
        rows = {}
        sound = [n for n, e in results[control].items() if e["level"] == "sound" and _tested(e, "plain", ev)]
        share = lambda n: (_boot(results[erased][n], "plain", weights) - 0.5) / np.maximum(
            _boot(results[control][n], "plain", weights) - 0.5, 1e-6)
        sound_share = np.median([share(n) for n in sound], axis=0) if sound else None
        for name, e in results[control].items():
            if e["level"] == "pseudo" or not _tested(e, "plain", ev):
                continue
            c, x = _boot(e, "plain", weights), _boot(results[erased][name], "plain", weights)
            row = {"level": e["level"], "control": e["plain"]["auc"], "erased": results[erased][name]["plain"]["auc"],
                   "change_ci": _ci(x - c)}
            if table[control][name]["plain"]["ci"][0] > 0.5:
                sh = (x - 0.5) / np.maximum(c - 0.5, 1e-6)
                row["share_kept"] = (results[erased][name]["plain"]["auc"] - 0.5) / (e["plain"]["auc"] - 0.5)
                row["share_kept_ci"] = _ci(sh)
                if sound_share is not None and e["level"] != "sound":
                    row["share_minus_sound_ci"] = _ci(sh - sound_share)
            rows[name] = row
        pairs_out[lab] = rows
    controls = [c for c, _ in cfg["pairs"].values()]
    erased_reps = [e for _, e in cfg["pairs"].values()]
    verdict = {}
    for name, e in first.items():
        if e["level"] in ("sound", "pseudo"):
            continue
        plain = [table[c][name]["plain"] for c in controls]
        lowo = [(table[r][name]["lowo"], pseudo_p95[r]) for r in erased_reps]
        lowo_c = [(table[c][name]["lowo"], pseudo_p95[c]) for c in controls]
        tested = all(p["tested"] for p in plain) and all(v["tested"] for v, _ in lowo + lowo_c)
        verdict[name] = {"level": e["level"], "tested": tested,
                         "present": tested and all(p["ci"][0] > 0.5 for p in plain),
                         "beyond_words_control": tested and all(v["ci"][0] > p for v, p in lowo_c),
                         "beyond_words_erased": tested and all(v["ci"][0] > p for v, p in lowo)}
    a_rep = cfg.get("sound_reference")
    sound_plain = [v["plain"]["auc"] for v in table.get(a_rep, {}).values() if v["level"] == "sound"]
    pseudo_lowo = [v["lowo"]["auc"] for r in reps for v in table[r].values() if v["level"] == "pseudo"
                   and v["lowo"]["tested"]]
    checks = {"sound_plain_median_on_reference": float(np.median(sound_plain)) if sound_plain else None,
              "classifier_strong_enough": bool(sound_plain) and float(np.median(sound_plain)) >= 0.70,
              "pseudo_lowo_median": float(np.median(pseudo_lowo)) if pseudo_lowo else None}
    meaning = [n for n, v in verdict.items() if v["level"] in ("category", "sentiment") and v["beyond_words_erased"]]
    grammar = [n for n, v in verdict.items() if v["level"] == "grammar" and v["beyond_words_erased"]]
    target = "meaning" if meaning else "grammar" if grammar else "none_beyond_words"
    return {"table": table, "pseudo_lowo_p95": pseudo_p95, "pairs": pairs_out, "verdict": verdict, "checks": checks,
            "passed_meaning": meaning, "passed_grammar": grammar, "target": target}


def summary_markdown(s: dict, cfg: dict) -> str:
    fmt = lambda v: "too few" if not v["tested"] else f"{v['auc']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]"
    reps = list(s["table"])
    lines = ["# Linguistic classifiers: summary", "",
             "Generated by `scripts/linguistic_classifiers.py --report`. Test sentences unseen in training, matched AUC "
             "(same block, word counts within the tolerance), block bootstrap. Rule: docs/LINGUISTIC_CLASSIFIERS.md §3.",
             "", f"**Target by the rule: {s['target']}.** Passed beyond words on both erased encoders: meaning "
             f"{s['passed_meaning'] or 'none'}, grammar {s['passed_grammar'] or 'none'}.", "",
             "Checks: " + ", ".join(f"{k} = {v}" for k, v in s["checks"].items()), ""]
    for readout, title in (("plain", "Plain"), ("lowo", "Leave-words-out")):
        lines += [f"## {title}", "", "| label | level | " + " | ".join(reps) + " |", "|---|---|" + "---|" * len(reps)]
        for name, row in s["table"][reps[0]].items():
            lines.append(f"| {name} | {row['level']} | " + " | ".join(fmt(s["table"][r][name][readout]) for r in reps)
                         + " |")
        if readout == "lowo":
            lines.append("| pseudo 95th pct | | " + " | ".join(f"{s['pseudo_lowo_p95'][r]:.3f}" for r in reps) + " |")
        lines.append("")
    lines += ["## Control to erased, plain", "", "| pair | label | level | control | erased | change [95% CI] | "
              "share kept [95% CI] | share minus sound's [95% CI] |", "|---|---|---|---|---|---|---|---|"]
    ci = lambda v: "" if v is None else f"[{v[0]:+.3f}, {v[1]:+.3f}]"
    for pair, rows in s["pairs"].items():
        for name, r in rows.items():
            kept = f"{r['share_kept']:.2f} {ci(r['share_kept_ci'])}" if "share_kept" in r else ""
            lines.append(f"| {pair} | {name} | {r['level']} | {r['control']:.3f} | {r['erased']:.3f} | "
                         f"{ci(r['change_ci'])} | {kept} | {ci(r.get('share_minus_sound_ci'))} |")
    lines += ["", "## Verdicts", "", "| label | level | tested | present | beyond words, control | beyond words, erased |",
              "|---|---|---|---|---|---|"]
    for name, v in s["verdict"].items():
        lines.append(f"| {name} | {v['level']} | {v['tested']} | {v['present']} | {v['beyond_words_control']} | "
                     f"{v['beyond_words_erased']} |")
    return "\n".join(lines) + "\n"
