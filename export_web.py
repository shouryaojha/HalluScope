"""Regenerate the public replay from the fitted bank and verified CPU examples."""

import json
from pathlib import Path

import numpy as np

from comparison_panel import ANSWER_A, ANSWER_B, QUESTION
from engine import QwenEngine
from probes import ProbeBank


ROOT = Path(__file__).resolve().parent


def recorded(name):
    data = json.loads((ROOT / "runtime" / name).read_text(encoding="utf-8"))
    if data["page_errors"]:
        raise ValueError(f"Recorded dashboard errors in {name}")
    return data


def measurement(bank, k, scores):
    layer = bank.selected_layer(k)
    if len(scores) != len(bank.metadata["layers"]) or not all(0 <= x <= 1 for x in scores):
        raise ValueError(f"Invalid layer measurements at prefix {k}")
    return {"k": k, "layer": layer, "risk": scores[layer - 1], "scores": scores}


def generation(engine, bank):
    # The browser log recorded only the last heatmap column. Repeat the exact
    # generation to capture all 28 layers at every earlier checkpoint as well.
    log = recorded("browser-verification.json")
    budget = log["checkpoints"][-1]
    tokens, marks = [], []
    answer = ""
    for event in engine.generate(log["question"], budget, bank.prefixes):
        if not event.text.startswith(answer):
            raise ValueError("The recorded answer must decode in incremental pieces.")
        tokens.append(event.text[len(answer):])
        answer = event.text
        if event.features is not None:
            scores = bank.score(event.count, event.features).tolist()
            marks.append(measurement(bank, event.count, scores))
    if answer != log["answer"] or [m["k"] for m in marks] != log["checkpoints"]:
        raise ValueError("Generation differs from the recorded browser run.")
    np.testing.assert_allclose([m["risk"] for m in marks], log["headline_scores"], atol=1e-6)
    np.testing.assert_allclose(marks[-1]["scores"], log["scores"], atol=1e-6)
    return {"question": log["question"], "answer": answer, "tokens": tokens, "marks": marks}


def comparison(engine, bank):
    log = recorded("comparison-verification.json")
    if QUESTION not in log["panelText"]:
        raise ValueError("The prepared question differs from the browser recording.")
    result = {"question": QUESTION}
    for side, answer, chart in zip(("a", "b"), (ANSWER_A, ANSWER_B), log["comparison"], strict=True):
        if answer not in log["panelText"] or chart["layers"] != bank.metadata["layers"]:
            raise ValueError("Recorded comparison does not match the supplied example.")
        ids = engine._answer_input(QUESTION, answer, max(bank.prefixes)).answer_ids
        tokens = [engine.tokenizer.decode([token]) for token in ids]
        if "".join(tokens).strip() != answer or len(tokens) != chart["prefixes"][-1]:
            raise ValueError("The tokenizer does not reproduce the recorded answer.")
        columns = zip(*chart["scores"], strict=True)
        marks = [measurement(bank, k, scores) for k, scores in zip(chart["prefixes"], columns, strict=True)]
        if [m["layer"] for m in marks] != chart["selected"]:
            raise ValueError("The probe selection differs from the recorded comparison.")
        result[side] = {"answer": answer, "tokens": tokens, "marks": marks}

    pairs = zip(result["a"]["tokens"], result["b"]["tokens"], strict=True)
    result["divergence"] = next(i for i, (a, b) in enumerate(pairs, 1) if a != b)
    result["common"] = result["divergence"] - 1
    for a, b in zip(result["a"]["marks"], result["b"]["marks"], strict=True):
        if a["k"] <= result["common"]:
            np.testing.assert_array_equal(a["scores"], b["scores"])
    return result


def evaluation(bank):
    meta = bank.metadata
    counts = {name: sum(labels.values()) for name, labels in meta["counts"].items()}
    rows = []
    for k in bank.prefixes:
        metric = meta["metrics"][str(k)]
        rows.append({"k": k, "layer": bank.selected_layer(k), "auroc": metric["test_auroc"],
                     "ci": metric["test_auroc_ci95"]})
    control = meta["question_only_tfidf"]
    baseline = {"auroc": control["test_auroc"], "ci": control["test_auroc_ci95"]}
    return {"dataset": meta["dataset"], "counts": counts, "rows": rows, "baseline": baseline}


def main():
    bank = ProbeBank.load()
    engine = QwenEngine(device="cpu", dtype="bfloat16")
    for key in ("model_id", "revision", "features_version"):
        if engine.provenance[key] != bank.metadata[key]:
            raise ValueError(f"Model and fitted probes differ on {key}")
    data = {
        "model": bank.metadata["model_id"], "revision": bank.metadata["revision"],
        "layers": len(bank.metadata["layers"]), "run": generation(engine, bank),
        "compare": comparison(engine, bank), "evaluation": evaluation(bank),
    }
    target = ROOT / "web" / "results.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified generation, both supplied answers and held-out metrics. Wrote {target}")


if __name__ == "__main__":
    main()
