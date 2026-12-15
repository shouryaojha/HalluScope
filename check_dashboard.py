"""Exercise the Streamlit generation and supplied-answer paths using real Qwen weights."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().with_name("app.py")


def assert_clean(page):
    assert not page.exception, [item.message for item in page.exception]
    assert not page.error, [item.value for item in page.error]


def check_empty():
    previous = os.environ.get("HALLUSCOPE_BUNDLE")
    try:
        with TemporaryDirectory() as tmp:
            os.environ["HALLUSCOPE_BUNDLE"] = str(Path(tmp) / "untrained.npz")
            at = AppTest.from_file(str(APP)).run(timeout=90)
            assert_clean(at)
            assert all(button.disabled for button in at.button)
            assert not at.get("plotly_chart")
    finally:
        if previous is None:
            os.environ.pop("HALLUSCOPE_BUNDLE", None)
        else:
            os.environ["HALLUSCOPE_BUNDLE"] = previous
    print("Untrained dashboard shows no scores and disables generation.", flush=True)


def check_live():
    at = AppTest.from_file(str(APP)).run(timeout=90)
    assert_clean(at)
    assert not at.button[0].disabled, "Fit the probes before running the UI check."
    assert len(at.dataframe) == 2, "Expected evaluation and class-count tables."
    at.text_area[0].set_value("Why does the Moon have phases?")
    at.number_input[0].set_value(5)
    at.button[0].click().run(timeout=360)
    assert_clean(at)
    run = at.session_state["latest_run"]
    assert run["status"] == "finished" and run["answer"].strip(), run
    assert 1 < run["count"] <= 5, "The live smoke test needs a multi-token answer."
    assert run["marks"] and run["marks"][0]["k"] == 1
    for mark in run["marks"] + ([run["endpoint"]] if run["endpoint"] else []):
        assert len(mark["scores"]) == 28
        assert all(0 <= value <= 1 for value in mark["scores"])
        assert mark["risk"] == mark["scores"][mark["layer"] - 1]
    assert len(at.get("plotly_chart")) == 3, "Expected layer, history and heatmap charts."
    assert list(at.dataframe[0].value["Layer"]) == list(range(1, 29))
    at.run(timeout=90)
    assert_clean(at)
    assert at.session_state["latest_run"]["id"] == run["id"], "Rerunning the UI lost the answer."
    print(
        f'Live dashboard generated {run["count"]} answer tokens. '
        f'Measured prefixes {[m["k"] for m in run["marks"]]} across 28 layers. '
        f'End reason: {run["end_reason"]}.',
        flush=True,
    )
    check_comparison(at)


def check_comparison(at):
    def compare():
        next(button for button in at.button if button.label == "Compare supplied answers").click()
        at.run(timeout=360)
        assert_clean(at)
        return at.session_state["comparison_result"]

    result = compare()
    common = result["common_prefix_tokens"]
    assert result["first_divergence"] is not None and common > 0
    first, second = result["a"], result["b"]
    a = {m["k"]: m for m in first["marks"]}
    b = {m["k"]: m for m in second["marks"]}
    shared = [k for k in a if k in b and k <= common]
    assert shared and any(k > common for k in a.keys() & b.keys())
    for k in shared:
        np.testing.assert_allclose(a[k]["scores"], b[k]["scores"], rtol=0, atol=1e-5)
    for side in (first, second):
        for m in [*side["marks"], side["final"]]:
            assert len(m["scores"]) == 28 and all(0 <= s <= 1 for s in m["scores"])
            assert m["risk"] == m["scores"][m["layer"] - 1]
            assert m["k"] <= side["analyzed_tokens"]
    print(f"Prepared pair: {common} common tokens. All 28 layer scores match at {shared}.", flush=True)
    prior_id = at.session_state["latest_run"]["id"]
    at.text_area(key="comparison_a").set_value("Yes.")
    at.text_area(key="comparison_b").set_value("Yes.")
    identical = compare()
    assert identical["first_divergence"] is None
    assert identical["common_prefix_tokens"] == identical["a"]["total_tokens"]
    np.testing.assert_allclose(identical["a"]["final"]["scores"], identical["b"]["final"]["scores"], atol=1e-5)
    assert at.session_state["latest_run"]["id"] == prior_id
    print("Identical supplied answers match across all 28 final scores; live run preserved.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empty-only", action="store_true")
    options = parser.parse_args()
    check_empty()
    if not options.empty_only:
        check_live()
