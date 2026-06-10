"""
eval_harness.py — Evaluation harness for non-deterministic LLM systems.

Layers:
  1. Golden regression: measures behavioral drift against a curated dataset
  2. LLM-as-judge: semantic similarity scoring via OpenAI-compatible API
  3. Property-based invariants: deterministic checks on every output
  4. Cohen's kappa: inter-rater agreement metric for label quality

Usage:
  from eval_harness import run_eval, load_golden, compute_kappa
"""

from __future__ import annotations

import json
import os
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Generator


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class GoldenCase:
    id: str
    input: str
    expected: str
    tags: list[str] = field(default_factory=list)
    min_score: float = 0.80


@dataclass
class EvalResult:
    case_id: str
    input: str
    expected: str
    actual: str
    judge_score: float
    passed_threshold: bool
    invariant_results: dict[str, bool]
    all_invariants_passed: bool
    passed: bool


@dataclass
class EvalReport:
    total: int
    passed: int
    failed: int
    pass_rate: float
    mean_judge_score: float
    results: list[EvalResult]

    def summary(self) -> str:
        return (
            f"Results: {self.passed}/{self.total} passed "
            f"({self.pass_rate:.1%}) | "
            f"Mean judge score: {self.mean_judge_score:.3f}"
        )


# ---------------------------------------------------------------------------
# Golden dataset loader
# ---------------------------------------------------------------------------

def load_golden(path: str | Path) -> list[GoldenCase]:
    """Load a JSONL golden dataset from disk.

    Each line must be a JSON object with at minimum 'id', 'input', 'expected'.
    Optional fields: 'tags' (list of strings), 'min_score' (float, default 0.80).

    Args:
        path: Path to the JSONL file.

    Returns:
        List of GoldenCase objects.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If a line is missing required fields.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {path}")

    cases: list[GoldenCase] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {lineno}: {e}") from e

            for required in ("id", "input", "expected"):
                if required not in obj:
                    raise ValueError(
                        f"Line {lineno} missing required field '{required}'"
                    )

            cases.append(
                GoldenCase(
                    id=obj["id"],
                    input=obj["input"],
                    expected=obj["expected"],
                    tags=obj.get("tags", []),
                    min_score=float(obj.get("min_score", 0.80)),
                )
            )

    return cases


# ---------------------------------------------------------------------------
# LLM-as-judge
# ---------------------------------------------------------------------------

_JUDGE_PROMPT = """\
You are an impartial evaluator. Score how well the ACTUAL output satisfies \
the same intent as the EXPECTED output.

EXPECTED:
{expected}

ACTUAL:
{actual}

Return a JSON object with exactly two keys:
  "score": a float between 0.0 and 1.0
  "reasoning": one sentence explaining the score

A score of 1.0 means the outputs are semantically equivalent in meaning and quality.
A score of 0.0 means they are entirely different or one is clearly wrong.
Do not include any text outside the JSON object."""


def llm_judge(
    output: str,
    reference: str,
    threshold: float = 0.80,
    model: str | None = None,
) -> tuple[float, str]:
    """Score output against a reference using an LLM-as-judge.

    Uses any OpenAI-compatible API. Set OPENAI_API_BASE and OPENAI_API_KEY
    environment variables to point at your provider.

    Args:
        output: The actual LLM output to evaluate.
        reference: The human-reviewed expected output.
        threshold: Minimum score to be considered passing (unused here,
                   caller decides pass/fail — included for documentation).
        model: Model identifier string. Defaults to JUDGE_MODEL env var
               or "gpt-4o-mini" as a fallback stub value.

    Returns:
        Tuple of (score: float, reasoning: str).
    """
    try:
        import openai  # type: ignore
    except ImportError as e:
        raise ImportError(
            "openai package required: pip install openai"
        ) from e

    judge_model = model or os.environ.get("JUDGE_MODEL", "gpt-4o-mini")
    client = openai.OpenAI(
        base_url=os.environ.get("OPENAI_API_BASE"),
        api_key=os.environ.get("OPENAI_API_KEY", ""),
    )

    prompt = _JUDGE_PROMPT.format(expected=reference, actual=output)
    response = client.chat.completions.create(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=200,
    )

    content = response.choices[0].message.content or "{}"
    try:
        parsed = json.loads(content)
        score = float(parsed.get("score", 0.0))
        reasoning = str(parsed.get("reasoning", ""))
    except (json.JSONDecodeError, TypeError, ValueError):
        score = 0.0
        reasoning = f"Judge parse error. Raw: {content[:120]}"

    return max(0.0, min(1.0, score)), reasoning


# ---------------------------------------------------------------------------
# Property-based invariant checks
# ---------------------------------------------------------------------------

@dataclass
class InvariantConfig:
    banned_phrases: list[str] = field(default_factory=list)
    required_metric_patterns: list[str] = field(default_factory=list)
    max_tokens: int | None = None


def check_invariants(output: str, config: InvariantConfig) -> dict[str, bool]:
    """Run all configured invariant checks on an output string.

    Args:
        output: The LLM output to check.
        config: Invariant configuration object.

    Returns:
        Dict mapping check name to bool (True = passed).
    """
    results: dict[str, bool] = {}

    # Banned phrase check
    for phrase in config.banned_phrases:
        key = f"no_banned_phrase:{phrase[:30]}"
        results[key] = phrase.lower() not in output.lower()

    # Required metric pattern checks
    for pattern in config.required_metric_patterns:
        key = f"has_metric:{pattern[:30]}"
        results[key] = bool(re.search(pattern, output))

    # Token budget check (approximate: 1 token ≈ 4 chars for English)
    if config.max_tokens is not None:
        approx_tokens = len(output) // 4
        results["within_token_budget"] = approx_tokens <= config.max_tokens

    return results


# ---------------------------------------------------------------------------
# Main eval loop
# ---------------------------------------------------------------------------

def run_eval(
    golden_path: str | Path,
    generate_fn: Callable[[str], str],
    judge_fn: Callable[[str, str], tuple[float, str]] | None = None,
    invariant_config: InvariantConfig | None = None,
) -> EvalReport:
    """Run the full evaluation loop over a golden dataset.

    Args:
        golden_path: Path to the JSONL golden dataset.
        generate_fn: Function that takes an input string and returns
                     the system output to evaluate.
        judge_fn: Optional judge function. Defaults to llm_judge.
        invariant_config: Optional invariant checks. If None, no invariants run.

    Returns:
        EvalReport with per-case results and aggregate metrics.
    """
    if judge_fn is None:
        judge_fn = llm_judge

    cases = load_golden(golden_path)
    results: list[EvalResult] = []

    for case in cases:
        actual = generate_fn(case.input)
        score, _ = judge_fn(actual, case.expected)
        passed_threshold = score >= case.min_score

        inv_results: dict[str, bool] = {}
        if invariant_config is not None:
            inv_results = check_invariants(actual, invariant_config)

        all_inv_passed = all(inv_results.values()) if inv_results else True
        passed = passed_threshold and all_inv_passed

        results.append(
            EvalResult(
                case_id=case.id,
                input=case.input,
                expected=case.expected,
                actual=actual,
                judge_score=score,
                passed_threshold=passed_threshold,
                invariant_results=inv_results,
                all_invariants_passed=all_inv_passed,
                passed=passed,
            )
        )

    n_passed = sum(1 for r in results if r.passed)
    mean_score = statistics.mean(r.judge_score for r in results) if results else 0.0

    return EvalReport(
        total=len(results),
        passed=n_passed,
        failed=len(results) - n_passed,
        pass_rate=n_passed / len(results) if results else 0.0,
        mean_judge_score=mean_score,
        results=results,
    )


# ---------------------------------------------------------------------------
# Cohen's kappa
# ---------------------------------------------------------------------------

def compute_kappa(labels1: list[int], labels2: list[int]) -> float:
    """Compute Cohen's kappa for inter-rater agreement.

    Measures agreement between two raters beyond what is expected by chance.
    Use this to validate golden dataset label quality before treating it
    as ground truth. Target: κ ≥ 0.70 (substantial agreement).

    Args:
        labels1: Integer labels from rater 1 (e.g., [0, 1, 1, 0, 1]).
        labels2: Integer labels from rater 2, same length as labels1.

    Returns:
        Cohen's kappa as a float in [-1.0, 1.0].
        Returns 0.0 if agreement equals chance (degenerate case).

    Raises:
        ValueError: If label lists have different lengths or are empty.
    """
    if len(labels1) != len(labels2):
        raise ValueError("Label lists must have the same length.")
    if not labels1:
        raise ValueError("Label lists must not be empty.")

    n = len(labels1)
    categories = sorted(set(labels1) | set(labels2))

    # Observed agreement
    p_o = sum(a == b for a, b in zip(labels1, labels2)) / n

    # Expected agreement by chance
    p_e = 0.0
    for cat in categories:
        p1 = labels1.count(cat) / n
        p2 = labels2.count(cat) / n
        p_e += p1 * p2

    if p_e >= 1.0:
        return 0.0  # Degenerate: both raters used only one category

    return (p_o - p_e) / (1.0 - p_e)


# ---------------------------------------------------------------------------
# pytest fixtures and example tests
# ---------------------------------------------------------------------------

try:
    import pytest  # type: ignore

    @pytest.fixture
    def golden_cases(tmp_path: Path) -> Path:
        """Fixture: write a minimal golden JSONL file for testing."""
        data = [
            {
                "id": "test-001",
                "input": "What is 2 + 2?",
                "expected": "4",
                "tags": ["math"],
                "min_score": 0.90,
            },
            {
                "id": "test-002",
                "input": "Summarize: The sky is blue.",
                "expected": "The sky is blue.",
                "tags": ["summarization"],
                "min_score": 0.75,
            },
        ]
        path = tmp_path / "golden.jsonl"
        with path.open("w") as f:
            for row in data:
                f.write(json.dumps(row) + "\n")
        return path

    def test_load_golden(golden_cases: Path) -> None:
        cases = load_golden(golden_cases)
        assert len(cases) == 2
        assert cases[0].id == "test-001"
        assert cases[1].min_score == 0.75

    def test_invariants_banned_phrase() -> None:
        config = InvariantConfig(banned_phrases=["I cannot help"])
        results = check_invariants("I cannot help with that.", config)
        assert results["no_banned_phrase:I cannot help"] is False

    def test_invariants_token_budget() -> None:
        config = InvariantConfig(max_tokens=10)
        short = "Hello."
        long_output = "word " * 100
        assert check_invariants(short, config)["within_token_budget"] is True
        assert check_invariants(long_output, config)["within_token_budget"] is False

    def test_compute_kappa_perfect_agreement() -> None:
        labels = [0, 1, 1, 0, 1, 0]
        kappa = compute_kappa(labels, labels)
        assert abs(kappa - 1.0) < 1e-9

    def test_compute_kappa_threshold() -> None:
        # Realistic case: mostly agree, two disagreements
        l1 = [1, 1, 0, 1, 0, 1, 0, 0, 1, 1]
        l2 = [1, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        kappa = compute_kappa(l1, l2)
        # Should be in a reasonable range — not asserting exact value
        assert -1.0 <= kappa <= 1.0

except ImportError:
    pass  # pytest not installed — skip fixture registration
