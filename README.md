# eval-harness-template

A lightweight, production-ready evaluation harness for non-deterministic AI systems. Tests LLM outputs using golden regression datasets, property-based invariants, and LLM-as-judge scoring.

---

## What It Does

LLM outputs are non-deterministic. Traditional unit tests break on any valid paraphrase. This harness solves that with three complementary layers:

1. **Golden regression** — a curated dataset of inputs with human-reviewed expected outputs. Measures whether prompt changes cause meaningful behavioral drift.
2. **Property-based invariants** — deterministic checks that must hold on every output regardless of phrasing (no banned phrases, required metrics present, token budget not exceeded).
3. **LLM-as-judge** — a second model evaluates semantic similarity between actual and expected output. Catches regressions that exact-match would miss.

Together, these give you a reliable signal on whether a prompt change, model upgrade, or retrieval change improved or degraded behavior.

---

## Quick Start

```bash
# 1. Install dependencies
pip install pytest openai scikit-learn

# 2. Set your LLM API endpoint
export OPENAI_API_BASE="https://your-openai-compatible-endpoint/v1"
export OPENAI_API_KEY="your-key"

# 3. Run the test suite
pytest test_eval.py -v
```

That's it. The harness will load the golden dataset, run your generator function, score outputs, and report pass/fail.

---

## Golden Dataset Format

Store your golden cases in a JSONL file (one JSON object per line):

```jsonl
{"id": "001", "input": "Summarize the Q3 revenue report in 2 sentences.", "expected": "Q3 revenue grew 12% YoY to $4.2B. Operating margin improved by 80bps driven by cost efficiency initiatives.", "tags": ["summarization", "finance"], "min_score": 0.75}
{"id": "002", "input": "What are the top 3 risks in the portfolio?", "expected": "The top three risks are interest rate exposure, credit concentration in the energy sector, and liquidity mismatch in short-duration assets.", "tags": ["risk", "extraction"], "min_score": 0.80}
{"id": "003", "input": "Draft a one-line rejection email for a vendor proposal.", "expected": "Thank you for your proposal; after careful consideration, we will not be moving forward at this time.", "tags": ["generation", "email"], "min_score": 0.70}
```

**Schema:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Unique identifier for the test case |
| `input` | string | yes | The prompt or query sent to your system |
| `expected` | string | yes | Human-reviewed reference output |
| `tags` | list[string] | no | Labels for filtering and reporting |
| `min_score` | float | no | Per-case threshold override (default: 0.80) |

Store golden files at `data/golden.jsonl`. Add new cases as you discover regressions in production.

---

## LLM-as-Judge Pattern

The harness uses a second LLM call to score semantic similarity between actual and expected outputs. This avoids false failures from valid paraphrases.

The judge prompt follows this structure:

```
You are an impartial evaluator. Score how well the ACTUAL output satisfies
the same intent as the EXPECTED output.

EXPECTED: {reference}
ACTUAL: {output}

Return a JSON object: {"score": <float 0.0-1.0>, "reasoning": "<one sentence>"}
A score of 1.0 means the outputs are semantically equivalent.
A score of 0.0 means they are entirely different in meaning or quality.
```

The judge model is configurable — point it at any OpenAI-compatible endpoint. Using the same model family as your production system as judge introduces self-serving bias; consider a different model family for critical evaluations.

---

## Invariant Tests

Invariants are deterministic checks that must pass regardless of phrasing. Add them to `eval_config.yaml`:

```yaml
invariants:
  banned_phrases:
    - "I cannot help with that"
    - "As an AI language model"
    - "I don't have access to real-time"
  required_metrics:
    - pattern: "\\d+(\\.\\d+)?%"
      description: "Output must contain at least one percentage"
  max_tokens: 500
```

**Example invariant test implementations:**

```python
# 1. Banned phrase check — catches prompt regressions that re-introduce refusal language
def test_no_banned_phrases(output: str, banned: list[str]) -> bool:
    return not any(phrase.lower() in output.lower() for phrase in banned)

# 2. Metric presence — ensures outputs contain quantitative evidence
def test_has_metric(output: str, pattern: str = r"\d+(\.\d+)?%") -> bool:
    import re
    return bool(re.search(pattern, output))

# 3. Token budget — prevents response bloat from prompt changes
def test_within_token_budget(output: str, max_tokens: int = 500) -> bool:
    # Approximate: 1 token ≈ 4 characters for English text
    return len(output) // 4 <= max_tokens
```

---

## Cohen's Kappa

When two evaluators — human or model — label the same outputs independently, Cohen's kappa measures how much they agree beyond random chance.

**Formula:**

```
κ = (p_o - p_e) / (1 - p_e)
```

Where `p_o` is observed agreement and `p_e` is expected agreement by chance.

**Interpretation:**

| κ value | Agreement level |
|---------|----------------|
| < 0.20 | Slight |
| 0.21 – 0.40 | Fair |
| 0.41 – 0.60 | Moderate |
| 0.61 – 0.80 | **Substantial** |
| > 0.80 | Almost perfect |

**Why ≥ 0.7 matters for AI evals:**

A golden dataset is only trustworthy if multiple reviewers would label it the same way. If your kappa between two human reviewers is below 0.7, the labels themselves are noisy — and a model trained or evaluated against them will inherit that noise. Run an inter-rater kappa check before treating any golden dataset as ground truth.

The harness includes `compute_kappa()` for this. Run it when you first create a golden dataset or after any large labeling effort.

Reference: [Cohen's kappa on Wikipedia](https://en.wikipedia.org/wiki/Cohen%27s_kappa)

---

## File Structure

```
eval-harness-template/
├── eval_harness.py       # Core harness: load, judge, invariants, kappa
├── test_eval.py          # pytest test file (import your generator here)
├── data/
│   └── golden.jsonl      # Your golden dataset
├── eval_config.yaml      # Invariant configuration
└── README.md
```

---

## License

MIT. Use freely. If this saves you a production incident, consider contributing a better golden dataset pattern back.
