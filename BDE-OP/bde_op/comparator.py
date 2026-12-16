"""No-model comparator consuming the EXACT evidence used by a Qwen variant."""
from collections import Counter

from process_evidence.pipeline import get_evidence


def predict(evidence, include_rules=False):
    alignment = evidence.get("alignment") or {}
    best = alignment.get("optimum")
    mapping = evidence.get("mapping", [])
    # Nonexact mappings never establish hard conformance without further review.
    exact = bool(mapping) and all(v and all(c["basis"] == "exact" for c in v) for v in mapping)
    structural = ("" if best is None or not exact or not alignment.get("optimum_proven")
                  or evidence.get("candidate_list_truncated")
                  else "normal" if best[0] == 0 else "anomalous")
    rules = [v for v in evidence.get("items", []) if v["kind"] == "semantic_prerequisite"] if include_rules else []
    if any(v["status"] == "violation" for v in rules):
        label = "anomalous"
    elif any(v["status"] == "ambiguous" for v in rules) and structural != "anomalous":
        label = ""
    else:
        label = structural
    explanations = []
    for item in evidence.get("items", []):
        if (item["kind"] == "alignment_deviation" or
                include_rules and item["kind"] == "semantic_prerequisite" and item["status"] == "violation"):
            if item["description"] not in explanations:
                explanations.append(item["description"])
    return dict(predicted_label=label, structural_label=structural,
                template_explanation=" ".join(explanations),
                uncertainty_policy="abstain on unavailable/unproven/nonexact/truncated structure; retain all samples")


def score(rows, include_rules=False):
    counts, outputs = Counter(), []
    for index, row in enumerate(rows):
        prediction = predict(get_evidence(row), include_rules)
        label, gold = prediction["predicted_label"], row["label"]
        if gold not in {"normal", "anomalous"}:
            raise ValueError("Invalid label")
        counts["samples"] += 1
        counts["covered"] += bool(label)
        counts["correct"] += label == gold
        counts["tp"] += label == gold == "anomalous"
        counts["fp"] += label == "anomalous" and gold == "normal"
        counts["fn_including_abstentions"] += gold == "anomalous" and label != "anomalous"
        outputs.append(dict(index=index, model_id=row.get("model_id"), reference_label=gold, **prediction))
    n = counts["samples"]
    if not n:
        raise ValueError("Empty evaluation data")
    p = counts["tp"]/max(1, counts["tp"]+counts["fp"])
    r = counts["tp"]/max(1, counts["tp"]+counts["fn_including_abstentions"])
    return outputs, dict(samples=n, coverage=counts["covered"]/n, counts=dict(counts),
        scores=dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0., accuracy=counts["correct"]/n),
        include_reviewed_rules=include_rules,
        limitations="Fixed evidence policy, not an optimal rule engine; template text is an alignment hypothesis, not a verified business root cause")
