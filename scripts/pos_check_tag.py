#!/usr/bin/env python
"""Part-of-speech check, step 2 (docs/POS_CHECK.md §2): tag every word of the train and BIT-val sentences.

    uv run --with spacy --with "en_core_web_sm @ <spacy-models release wheel 3.8.0>" python scripts/pos_check_tag.py

A word (whitespace token of the raw sentence that survives BIT's normalization) gets the universal tag of its first
non-punctuation spaCy token. Writes data/processed/pos_check/tags.json: {split: [[tag per word] per trial]}.
"""
import json
import string
import sys
from pathlib import Path

import numpy as np
import spacy

ROOT = Path(__file__).resolve().parents[1]
STRIP = str.maketrans("", "", string.punctuation.replace("'", ""))


def main() -> int:
    z = np.load(ROOT / "data/processed/pos_check/frames.npz", allow_pickle=True)
    nlp = spacy.load("en_core_web_sm")
    out, n_bad = {}, 0
    for split in ("train", "val"):
        raws = [str(s) for s in z[f"{split}/raw_sentences"]]
        rows = []
        for raw, doc in zip(raws, nlp.pipe(raws, batch_size=256)):
            tags, pos = [], 0
            for w in raw.split():
                start = raw.index(w, pos)
                pos = start + len(w)
                if not w.translate(STRIP).strip():
                    continue  # pure punctuation: no word after normalization
                toks = [t for t in doc if start <= t.idx < pos and not t.is_punct]
                tags.append(toks[0].pos_ if toks else "X")
            n_words = len(raw.translate(STRIP).lower().split())
            if len(tags) != n_words:
                n_bad += 1
                tags = ["X"] * n_words
            rows.append(tags)
        out[split] = rows
    (ROOT / "data/processed/pos_check/tags.json").write_text(json.dumps({"tagger": f"spacy {spacy.__version__} en_core_web_sm", "tags": out}))
    flat = [t for s in out.values() for r in s for t in r]
    print(len(flat), "words;", n_bad, "trials untaggable;", {t: flat.count(t) for t in sorted(set(flat))})
    return 0


if __name__ == "__main__":
    sys.exit(main())
