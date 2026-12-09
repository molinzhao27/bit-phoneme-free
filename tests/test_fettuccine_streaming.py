"""CPU unit tests for Gate 0b v2 audited FETTUCCINE streaming policies & metrics."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments.fettuccine_streaming import (  # noqa: E402
    StreamingPolicyState,
    WordTrajectory,
    aggregate_scores,
    compute_speech_span_laal_ms,
    lcp_length,
    prefix_edit_distance,
    score_trial,
    token_word_boundaries,
    word_safe_token_prefix,
)


class DummyTokenizer:
    def __init__(self, vocab: dict[int, str]):
        self.vocab = vocab

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.vocab[i] for i in ids)


def test_word_safe_boundary_excludes_unclosed_trailing_word():
    tok = DummyTokenizer({1: " play", 2: "ing", 3: " ball", 4: "s"})
    spans = token_word_boundaries(tok, [1, 2, 3, 4])
    assert spans == [(0, 2, "playing"), (2, 4, "balls")]
    # When allow_trailing_word=False (open non-EOS prefix), trailing word cannot be locked.
    assert word_safe_token_prefix(tok, [1, 2, 3, 4], 4, allow_trailing_word=False) == 2
    assert word_safe_token_prefix(tok, [1, 2], 2, allow_trailing_word=False) == 0
    # When allow_trailing_word=True (EOS or final), trailing word may be locked.
    assert word_safe_token_prefix(tok, [1, 2, 3, 4], 4, allow_trailing_word=True) == 4
    assert word_safe_token_prefix(tok, [1, 2, 3, 4], 3, allow_trailing_word=True) == 2


def test_append_only_has_zero_erasure_on_open_subword_prefix():
    tok = DummyTokenizer({1: " two", 2: " month", 3: "s", 4: " ago"})
    st = StreamingPolicyState("append_only", "append_only")
    # Open prefix (ended=False): " month" is unclosed so only "two" is displayed & committed.
    st.step(tok, [1, 2], [-0.1, -0.1], 640, False, ended=False)
    assert st.committed_ids == (1,)
    assert st.traj.words == ("two",)
    # Next chunk finishes "months" and emits EOS.
    st.step(tok, [1, 2, 3, 4], [-0.1, -0.1, -0.1, -0.1], 1280, True, ended=True)
    assert st.traj.total_erased == 0
    assert st.traj.words == ("two", "months", "ago")


def test_edit_help_rate_never_credits_newly_appended_words():
    # Carbon audit counterexample: corrupting "write" -> "wrong" while appending "now please"
    # MUST be scored as edits_hurt, NOT edits_helped.
    tok = DummyTokenizer({1: " i", 2: " think", 3: " write", 4: " wrong", 5: " now", 6: " please"})
    st = StreamingPolicyState("unconstrained", "unconstrained")
    st.step(tok, [1, 2, 3], [-0.1] * 3, 1000, False, ended=True, spoken_words_so_far=3)
    st.step(tok, [1, 2, 4, 5, 6], [-0.1] * 5, 2000, True, ended=True, spoken_words_so_far=5)

    row = score_trial(
        trial_id=0,
        day=1,
        ref="i think write now please",
        trial_duration_ms=2000,
        word_intervals_ms=[(100, 300), (300, 600), (600, 1000), (1100, 1500), (1500, 1900)],
        state=st,
        append_only_text="i think write now please",
    )
    assert row["edits_helped"] == 0
    assert row["edits_hurt"] == 1


def test_missing_append_comparator_is_distinct_from_a_measured_empty_transcript():
    state = StreamingPolicyState("unconstrained", "unconstrained")
    missing = score_trial(0, 1, "two words", 320, None, state, None)
    empty = score_trial(1, 1, "two words", 320, None, state, "")
    assert missing["word_edits"] == empty["word_edits"] == 2
    assert missing["append_word_edits"] is None and empty["append_word_edits"] == 2
    assert aggregate_scores([empty])["append_only_wer"] == 1.0
    for cohort in ([missing], [missing, empty]):
        summary = aggregate_scores(cohort)
        for key in ("append_only_wer", "net_gain_vs_append_pp", "rescues_vs_append", "regressions_vs_append"):
            assert summary[key] is None


def test_alignatt_withholds_edge_and_low_valid_mass_tokens():
    tok = DummyTokenizer({1: " hello", 2: " world", 3: " ghost"})
    st = StreamingPolicyState("alignatt_600", "alignatt", param=600.0)
    # Token 1: safe peak (40) & high valid mass (0.9); Token 2: low valid mass (0.2 -> pad sink!).
    st.step(
        tok,
        [1, 2, 3],
        [-0.1, -0.1, -0.1],
        2000,
        False,
        ended=True,
        attn_peaks_bins=[40.0, 0.0, 85.0],
        attn_valid_mass=[0.9, 0.2, 0.8],
        prefix_bins_scaled=100.0,
    )
    assert st.committed_ids == (1,)
    assert st.traj.words == ("hello",)


def test_prefix_edit_distance_and_stratified_upl():
    assert prefix_edit_distance(["i", "write", "now"], ["i", "write"]) == 0
    assert prefix_edit_distance(["i", "write", "now"], ["i", "wrong"]) == 1
    assert prefix_edit_distance(["i", "write", "now"], ["uh", "i", "write"]) == 1

    tok = DummyTokenizer({1: " i", 2: " write", 3: " right", 4: " now"})
    st = StreamingPolicyState("unconstrained", "unconstrained")
    st.step(tok, [1, 3], [-0.1, -0.5], 1000, False, ended=True, spoken_words_so_far=1)
    st.step(tok, [1, 2, 4], [-0.1, -0.1, -0.1], 2000, True, ended=True, spoken_words_so_far=3)

    row = score_trial(
        trial_id=0,
        day=1,
        ref="i write now",
        trial_duration_ms=2000,
        word_intervals_ms=[(200, 600), (700, 1300), (1400, 1900)],
        state=st,
        append_only_text="i right now",
    )
    assert row["edits_helped"] == 1
    assert row["edits_hurt"] == 0
    assert row["stab_upl_nonfinal_ms"] == [400.0, 700.0]
    assert row["stab_upl_final_ms"] == [100.0]

    agg = aggregate_scores([row])
    assert agg["wer"] == 0.0
    assert agg["capped_wer_mean"] == 0.0
    assert agg["catastrophic_trial_rate"] == 0.0
    assert agg["normalized_erasure_ref"] == pytest.approx(1 / 3)
    assert agg["edit_help_rate"] == 1.0
    assert compute_speech_span_laal_ms([1000, 2000, 2000], 3, 200.0, 1900.0) is not None
    assert lcp_length([1, 2, 3], [1, 2, 4]) == 2
