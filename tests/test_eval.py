"""Real tests for eval_harness — exercise the actual public API.

No network calls: run_eval is driven with injected generate_fn / judge_fn,
which is the documented integration path. llm_judge (the only function that
needs a live OpenAI-compatible endpoint) is covered by an import-guard test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval_harness import (
    EvalReport,
    GoldenCase,
    InvariantConfig,
    check_invariants,
    compute_kappa,
    load_golden,
    run_eval,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def golden_file(tmp_path: Path) -> Path:
    """Write a minimal valid golden JSONL dataset."""
    rows = [
        {"id": "001", "input": "2+2?", "expected": "4", "tags": ["math"], "min_score": 0.90},
        {"id": "002", "input": "sky color?", "expected": "blue"},  # defaults exercised
    ]
    path = tmp_path / "golden.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


# ---------------------------------------------------------------------------
# load_golden
# ---------------------------------------------------------------------------

def test_load_golden_parses_all_fields(golden_file: Path) -> None:
    cases = load_golden(golden_file)
    assert len(cases) == 2
    assert isinstance(cases[0], GoldenCase)
    assert cases[0].id == "001"
    assert cases[0].input == "2+2?"
    assert cases[0].expected == "4"
    assert cases[0].tags == ["math"]
    assert cases[0].min_score == 0.90


def test_load_golden_applies_defaults(golden_file: Path) -> None:
    cases = load_golden(golden_file)
    assert cases[1].tags == []          # default_factory
    assert cases[1].min_score == 0.80    # documented default


def test_load_golden_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text(
        '{"id":"a","input":"i","expected":"e"}\n\n   \n'
        '{"id":"b","input":"i","expected":"e"}\n',
        encoding="utf-8",
    )
    assert len(load_golden(path)) == 2


def test_load_golden_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_golden("/nonexistent/path/golden.jsonl")


def test_load_golden_invalid_json_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{not valid json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON on line 1"):
        load_golden(path)


def test_load_golden_missing_required_field_raises(tmp_path: Path) -> None:
    path = tmp_path / "miss.jsonl"
    path.write_text('{"id":"a","input":"i"}\n', encoding="utf-8")  # no 'expected'
    with pytest.raises(ValueError, match="missing required field 'expected'"):
        load_golden(path)


# ---------------------------------------------------------------------------
# check_invariants
# ---------------------------------------------------------------------------

def test_invariant_banned_phrase_fails_when_present() -> None:
    cfg = InvariantConfig(banned_phrases=["I cannot help"])
    res = check_invariants("Sorry, I cannot help with that.", cfg)
    assert res["no_banned_phrase:I cannot help"] is False


def test_invariant_banned_phrase_passes_when_absent() -> None:
    cfg = InvariantConfig(banned_phrases=["I cannot help"])
    res = check_invariants("Here is the answer.", cfg)
    assert res["no_banned_phrase:I cannot help"] is True


def test_invariant_banned_phrase_is_case_insensitive() -> None:
    cfg = InvariantConfig(banned_phrases=["BANNED"])
    res = check_invariants("this is banned text", cfg)
    assert res["no_banned_phrase:BANNED"] is False


def test_invariant_required_metric_pattern() -> None:
    cfg = InvariantConfig(required_metric_patterns=[r"\d+(\.\d+)?%"])
    key = "has_metric:" + r"\d+(\.\d+)?%"[:30]
    assert check_invariants("revenue grew 12%", cfg)[key] is True
    assert check_invariants("revenue grew a lot", cfg)[key] is False


def test_invariant_token_budget() -> None:
    cfg = InvariantConfig(max_tokens=10)
    assert check_invariants("Hello.", cfg)["within_token_budget"] is True
    assert check_invariants("word " * 100, cfg)["within_token_budget"] is False


def test_invariant_empty_config_yields_no_checks() -> None:
    assert check_invariants("anything", InvariantConfig()) == {}


# ---------------------------------------------------------------------------
# compute_kappa
# ---------------------------------------------------------------------------

def test_kappa_perfect_agreement() -> None:
    labels = [0, 1, 1, 0, 1, 0]
    assert abs(compute_kappa(labels, labels) - 1.0) < 1e-9


def test_kappa_in_valid_range() -> None:
    l1 = [1, 1, 0, 1, 0, 1, 0, 0, 1, 1]
    l2 = [1, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    assert -1.0 <= compute_kappa(l1, l2) <= 1.0


def test_kappa_known_value() -> None:
    # Hand-computed: n=4, agree on 3/4. p_o=0.75.
    # l1 marginals: 0->2/4, 1->2/4 ; l2 marginals: 0->2/4, 1->2/4
    # p_e = 0.5*0.5 + 0.5*0.5 = 0.5. kappa = (0.75-0.5)/(1-0.5) = 0.5
    l1 = [0, 0, 1, 1]
    l2 = [0, 1, 1, 1]
    # l2 marginals: 0->1/4, 1->3/4 ; l1: 0->2/4,1->2/4
    # p_e = (2/4)(1/4) + (2/4)(3/4) = 0.125 + 0.375 = 0.5 ; p_o = 3/4
    assert abs(compute_kappa(l1, l2) - 0.5) < 1e-9


def test_kappa_degenerate_single_category() -> None:
    # Both raters always say 1 -> p_e == 1.0 -> documented 0.0 return
    assert compute_kappa([1, 1, 1], [1, 1, 1]) == 0.0


def test_kappa_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="same length"):
        compute_kappa([0, 1], [0])


def test_kappa_empty_raises() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        compute_kappa([], [])


# ---------------------------------------------------------------------------
# run_eval — full loop with injected generate_fn + judge_fn (no network)
# ---------------------------------------------------------------------------

def test_run_eval_all_pass(golden_file: Path) -> None:
    report = run_eval(
        golden_file,
        generate_fn=lambda inp: "anything",
        judge_fn=lambda actual, expected: (1.0, "perfect"),
    )
    assert isinstance(report, EvalReport)
    assert report.total == 2
    assert report.passed == 2
    assert report.failed == 0
    assert report.pass_rate == 1.0
    assert report.mean_judge_score == 1.0


def test_run_eval_threshold_failure(golden_file: Path) -> None:
    # Score 0.85 passes case 002 (min 0.80) but fails case 001 (min 0.90)
    report = run_eval(
        golden_file,
        generate_fn=lambda inp: "x",
        judge_fn=lambda actual, expected: (0.85, "ok"),
    )
    assert report.passed == 1
    assert report.failed == 1
    by_id = {r.case_id: r for r in report.results}
    assert by_id["001"].passed is False
    assert by_id["001"].passed_threshold is False
    assert by_id["002"].passed is True


def test_run_eval_invariant_failure_fails_case(golden_file: Path) -> None:
    # Judge says perfect, but a banned phrase trips the invariant -> case fails
    cfg = InvariantConfig(banned_phrases=["forbidden"])
    report = run_eval(
        golden_file,
        generate_fn=lambda inp: "this is forbidden",
        judge_fn=lambda actual, expected: (1.0, "perfect"),
        invariant_config=cfg,
    )
    assert report.passed == 0
    for r in report.results:
        assert r.passed_threshold is True
        assert r.all_invariants_passed is False
        assert r.passed is False


def test_run_eval_passes_actual_output_through(golden_file: Path) -> None:
    report = run_eval(
        golden_file,
        generate_fn=lambda inp: f"echo:{inp}",
        judge_fn=lambda actual, expected: (1.0, ""),
    )
    by_id = {r.case_id: r for r in report.results}
    assert by_id["001"].actual == "echo:2+2?"


def test_eval_report_summary_string(golden_file: Path) -> None:
    report = run_eval(
        golden_file,
        generate_fn=lambda inp: "x",
        judge_fn=lambda actual, expected: (1.0, ""),
    )
    s = report.summary()
    assert "2/2 passed" in s
    assert "100.0%" in s


# ---------------------------------------------------------------------------
# llm_judge — covered without a live endpoint via the import guard
# ---------------------------------------------------------------------------

def test_llm_judge_requires_openai_or_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """If openai is importable, llm_judge will try to hit an endpoint; we only
    assert the documented ImportError contract when it is absent."""
    import builtins
    import eval_harness

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "openai":
            raise ImportError("simulated missing openai")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="openai package required"):
        eval_harness.llm_judge("out", "ref")
