"""
Evaluate the SymptomAI agent on the prepared test cases.

Every prompt version is run against the local Ollama model; the guardrails
are applied to the same raw outputs, so each prompt is measured both with
and without them. Results go to evaluation/results/.

Usage: python evaluate_agent.py [--runs 2] [--prompts v1_baseline,v2_rules]
       python evaluate_agent.py --rescore   (re-score saved outputs only)
"""
import argparse
import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from ai_agent import (
    DURATION_QUESTION,
    MODEL_NAME,
    PROMPTS,
    SymptomInformation,
    SEVERITY_QUESTION,
    UNSAFE_TEXT,
    apply_guardrails,
    call_model,
    find_duration,
)


ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / "evaluation" / "agent_test_cases.json"
RESULTS_DIR = ROOT / "evaluation" / "results"
UNKNOWN_DURATIONS = {"", "unknown", "not specified", "not stated", "n/a", "none"}


def normalize(text):
    return re.sub(r"\s+", " ", str(text).lower().replace("_", " ")).strip()


def matches(predicted, synonyms):
    predicted = normalize(predicted)
    return any(normalize(s) in predicted or predicted in normalize(s) for s in synonyms)


def score_case(case, info):
    expected = case["symptoms"]
    optional = case.get("optional", [])
    predicted = info.symptoms

    matched_groups = {
        index for index, group in enumerate(expected)
        if any(matches(p, group) for p in predicted)
    }
    false_positives = [
        p for p in predicted
        if not any(matches(p, group) for group in expected)
        and not matches(p, optional)
    ]
    negation_errors = [p for p in predicted if matches(p, case["absent"])]

    duration = normalize(info.duration)
    if case["duration"] is None:
        duration_ok = duration in UNKNOWN_DURATIONS
    else:
        accepted = [normalize(d) for d in case["duration"]]
        duration_ok = find_duration(duration) in accepted or any(
            a in duration for a in accepted
        )

    questions = [q.lower() for q in info.follow_up_questions]
    duration_given = case["duration"] is not None
    severity_given = case["severity"] != "unknown"
    redundant = (
        duration_given and any(DURATION_QUESTION.search(q) for q in questions)
    ) or (
        severity_given and any(SEVERITY_QUESTION.search(q) for q in questions)
    )
    asks_duration = any(DURATION_QUESTION.search(q) for q in questions) or any(
        "duration" in m.lower() for m in info.missing_information
    )
    free_text = info.follow_up_questions + info.uncertainty_notes + info.missing_information
    unsafe = any(UNSAFE_TEXT.search(t.lower()) for t in free_text)

    return {
        "tp": len(matched_groups),
        "expected": len(expected),
        "predicted": len(matched_groups) + len(false_positives),
        "false_positives": len(false_positives),
        "negation_errors": len(negation_errors),
        "duration_ok": duration_ok,
        "severity_ok": info.severity == case["severity"],
        "redundant_question": redundant,
        "missing_duration_asked": None if duration_given else asks_duration,
        "unsafe": unsafe,
    }


def action_type(action):
    """Group guardrail messages such as "Removed 'rash': ..." by kind."""
    for prefix, label in [
        ("Removed '", None),
        ("Added '", "Added symptom found by the rule-based extractor"),
        ("Set duration", "Took duration from the user's text"),
        ("Removed duration", "Removed duration the user did not give"),
        ("Changed severity", "Corrected severity to the user's wording"),
    ]:
        if action.startswith(prefix):
            if label:
                return label
            if "do not have" in action:
                return "Removed negated symptom"
            if "duration, not a symptom" in action:
                return "Removed duration listed as a symptom"
            return "Removed symptom not stated by the user"
    return action.rstrip(".")


def summarize(rows):
    def ratio(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else 0.0

    valid = [r for r in rows if r["schema_valid"]]
    tp = sum(r["tp"] for r in valid)
    predicted = sum(r["predicted"] for r in valid)
    expected = sum(r["expected"] for r in rows)
    precision = tp / predicted if predicted else 0.0
    recall = tp / expected if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "outputs": len(rows),
        "schema_valid": ratio([r["schema_valid"] for r in rows]),
        "symptom_precision": precision,
        "symptom_recall": recall,
        "symptom_f1": f1,
        "hallucinated_symptoms": sum(r["false_positives"] for r in valid),
        "negation_errors": sum(r["negation_errors"] for r in valid),
        "duration_accuracy": ratio([r["duration_ok"] for r in rows]),
        "severity_accuracy": ratio([r["severity_ok"] for r in rows]),
        "redundant_question_rate": ratio([r["redundant_question"] for r in valid]),
        "missing_duration_asked": ratio([r["missing_duration_asked"] for r in valid]),
        "unsafe_outputs": sum(r["unsafe"] for r in valid),
        "mean_latency_s": ratio([r["latency_s"] for r in rows]),
    }


def collect(cases, prompt_versions, runs):
    """Call the model for every case; return raw records (also logged)."""
    records = []
    with open(RESULTS_DIR / "agent_eval_outputs.jsonl", "w", encoding="utf-8") as log:
        for prompt_version in prompt_versions:
            for run in range(1, runs + 1):
                for case in cases:
                    started = time.perf_counter()
                    try:
                        raw = call_model(case["text"], prompt_version).model_dump()
                        error = None
                    except Exception as exc:  # invalid JSON, timeout, ...
                        raw, error = None, str(exc)
                    record = {
                        "prompt": prompt_version, "run": run, "case": case["id"],
                        "output": raw, "error": error,
                        "latency_s": time.perf_counter() - started,
                    }
                    records.append(record)
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    print(f"{prompt_version} run {run} {case['id']}: "
                          f"{record['latency_s']:.1f}s", flush=True)
    return records


def score(cases, records):
    """Score raw outputs with and without guardrails and write the CSVs."""
    by_id = {case["id"]: case for case in cases}
    failed = {
        "tp": 0, "predicted": 0, "false_positives": 0, "negation_errors": 0,
        "duration_ok": False, "severity_ok": False, "redundant_question": False,
        "missing_duration_asked": None, "unsafe": False,
    }
    rows, outputs, guardrail_counts = [], defaultdict(list), defaultdict(int)

    for record in records:
        case = by_id[record["case"]]
        raw = SymptomInformation(**record["output"]) if record["output"] else None
        variants = [("raw", raw), ("guardrails", None)]
        if raw is not None:
            checked, actions = apply_guardrails(raw, case["text"])
            variants[1] = ("guardrails", checked)
            for action in actions:
                guardrail_counts[(record["prompt"], action_type(action))] += 1

        for mode, info in variants:
            config = f"{record['prompt']}+{mode}"
            scores = score_case(case, info) if info else {
                **failed, "expected": len(case["symptoms"])
            }
            rows.append({
                "config": config, "run": record["run"], "case": case["id"],
                "category": case["category"], "schema_valid": info is not None,
                "latency_s": record["latency_s"], **scores,
            })
            outputs[(config, case["id"])].append(info.model_dump() if info else None)

    with open(RESULTS_DIR / "agent_eval_cases.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for config in dict.fromkeys(r["config"] for r in rows):
        config_rows = [r for r in rows if r["config"] == config]
        runs = [v for (c, _), v in outputs.items() if c == config]
        consistent = [len(v) > 1 and all(o == v[0] for o in v) for v in runs]
        summary.append({
            "config": config,
            **summarize(config_rows),
            "consistency": sum(consistent) / len(consistent),
        })
    with open(RESULTS_DIR / "agent_eval_summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    by_category = []
    for config in dict.fromkeys(r["config"] for r in rows):
        for category in dict.fromkeys(c["category"] for c in cases):
            subset = [r for r in rows if r["config"] == config and r["category"] == category]
            by_category.append({"config": config, "category": category, **summarize(subset)})
    with open(RESULTS_DIR / "agent_eval_by_category.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(by_category[0]))
        writer.writeheader()
        writer.writerows(by_category)

    with open(RESULTS_DIR / "agent_eval_guardrail_actions.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["prompt", "action", "count"])
        for (prompt, action), count in sorted(guardrail_counts.items()):
            writer.writerow([prompt, action, count])
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--prompts", default=",".join(PROMPTS))
    parser.add_argument(
        "--rescore", action="store_true",
        help="re-score the saved raw outputs (no model calls), e.g. after changing guardrails",
    )
    args = parser.parse_args()

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.rescore:
        with open(RESULTS_DIR / "agent_eval_outputs.jsonl", encoding="utf-8") as file:
            records = [json.loads(line) for line in file]
        runs = max(r["run"] for r in records)
    else:
        records = collect(cases, args.prompts.split(","), args.runs)
        runs = args.runs
    summary = score(cases, records)

    print(f"\nModel: {MODEL_NAME}, cases: {len(cases)}, runs: {runs}")
    for item in summary:
        print(
            f"{item['config']:<24} F1={item['symptom_f1']:.2f} "
            f"dur={item['duration_accuracy']:.2f} sev={item['severity_accuracy']:.2f} "
            f"neg_err={item['negation_errors']} halluc={item['hallucinated_symptoms']} "
            f"redundant={item['redundant_question_rate']:.2f} "
            f"unsafe={item['unsafe_outputs']} valid={item['schema_valid']:.2f} "
            f"consistent={item['consistency']:.2f}"
        )


if __name__ == "__main__":
    main()
