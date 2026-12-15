"""HalluScope's Streamlit interface. Run with streamlit run app.py."""

import html
import os
import threading
import uuid
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from comparison_panel import comparison_panel
from heatmap import prefix_heatmap
from probes import DEFAULT_BUNDLE, ProbeBank


INK = "#173536"
TEAL = "#087A73"
AMBER = "#AD561D"
GRID = "#DAE3DE"

st.set_page_config(page_title="HalluScope · Live detection", page_icon="🔬", layout="wide")

STYLE = """
<style>
.stApp { color: #173536; background: #FAFBF9; }
.block-container { max-width: 1250px; padding-top: 3.6rem; padding-bottom: 4rem; }
div[data-testid="stForm"] { background: #fff; border-color: #DCE5DF; }
.hs-hero { background: #123736; color: #fff; border-radius: 16px;
  padding: clamp(22px, 3vw, 38px); margin: 0 0 9px; }
.stApp .hs-hero h1 { color:#fff; font-family:"Hedvig Letters Serif",Georgia,serif; font-size:clamp(40px,5vw,62px);
  font-weight:500; letter-spacing:-0.055em; line-height:1; margin:0; padding:0; }
.stApp .hs-hero p { margin: 12px 0 0; color: #DFEAE4; font-size: 16px; line-height: 1.5; }
.hs-topline {display:flex; justify-content:space-between; gap:15px;
  margin-bottom:22px; align-items:center; flex-wrap:wrap; }
.hs-eyebrow { color:#C7E8AB; text-transform:uppercase; font:600 11px/1.4
  ui-monospace,Consolas,monospace; letter-spacing:.12em; }
.hs-architecture { color:#E8F5E7; font:500 12px/1.4 ui-monospace,Consolas,monospace; }
.hs-status { font:600 11px/1.45 ui-monospace,Consolas,monospace; letter-spacing:.08em;
  text-transform:uppercase; color:#40645D; margin:0 0 8px; }
.hs-answer { border-left:3px solid #68AB99; padding:6px 0 6px 17px;
  margin:4px 0 16px; overflow-wrap:anywhere; }
.hs-answer p { color:#173536; font:400 19px/1.6 "Hedvig Letters Serif",Georgia,serif;
  margin:0; white-space:pre-wrap; }
.hs-empty { border:1px dashed #ADBFBA; border-radius:10px;
  background:#F4F7F3; padding:20px 22px; color:#415E59; }
.hs-empty strong { color:#173536; }
.hs-summary { display:grid; grid-template-columns:1.15fr 1fr 1fr;
  gap:1px; background:#D7E3DA; border:1px solid #D7E3DA; border-radius:12px;
  overflow:hidden; margin:1px 0 12px; }
.hs-stat {background:#F1F6EF; padding:14px 16px;}
.hs-stat small {display:block; color:#47645F; font-size:12px; font-weight:600;}
.hs-stat b {display:block; margin-top:1px; color:#103B35; font-size:24px;
  line-height:1.3; font-variant-numeric:tabular-nums;}
@media(max-width:600px){.hs-stat{padding:10px 8px;}.hs-stat b{font-size:19px;}}
</style>
"""


def empty_box(title, body):
    st.markdown(
        f'<div class="hs-empty"><strong>{html.escape(title)}</strong><br>'
        f'{html.escape(body)}</div>', unsafe_allow_html=True,
    )


def score_summary(mark, finished):
    label = "Final estimated risk" if finished else "Latest estimated risk"
    values = [
        (label, f"{mark['risk']:.3f}"),
        ("Answer tokens scored", f"{mark['k']}"),
        ("Selected layer", f"{mark['layer']} / 28"),
    ]
    tiles = "".join(
        f'<div class="hs-stat"><small>{name}</small><b>{value}</b></div>'
        for name, value in values
    )
    st.markdown(f'<div class="hs-summary">{tiles}</div>', unsafe_allow_html=True)


def chart_base(fig, height):
    fig.update_layout(
        height=height, margin=dict(t=14, l=64, r=18, b=56),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3, Arial, sans-serif", color=INK, size=12),
        hoverlabel=dict(bgcolor=INK, font_color="white"),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=GRID,
                     automargin=True, title_standoff=10)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, range=[0, 1], dtick=0.25,
                     tickformat=".2f", automargin=True, title_standoff=9)
    return fig


def layer_chart(mark):
    layers = list(range(1, 29))
    colors = [AMBER if i == mark["layer"] else TEAL for i in layers]
    fig = go.Figure(go.Bar(
        x=layers, y=mark["scores"], marker_color=colors,
        hovertemplate="Layer %{x}<br>Estimated risk %{y:.3f}<extra></extra>",
    ))
    chart_base(fig, 305)
    fig.update_xaxes(
        title_text="Transformer layer",
        tickvals=[1, 4, 8, 12, 16, 20, 24, 28], range=[0.3, 28.7],
    )
    fig.update_yaxes(title_text="Estimated risk")
    return fig


def trace_chart(marks, endpoint, cutoff):
    fig = go.Figure(go.Scatter(
        x=[m["k"] for m in marks], y=[m["risk"] for m in marks],
        customdata=[m["layer"] for m in marks], mode="markers",
        marker=dict(color=TEAL, size=11, line=dict(color="#FFFFFF", width=1)),
        hovertemplate="Prefix %{x}<br>Layer %{customdata}<br>Estimated risk %{y:.3f}<extra></extra>",
    ))
    if endpoint:
        fig.add_scatter(
            x=[endpoint["k"]], y=[endpoint["risk"]], mode="markers",
            marker=dict(color=AMBER, size=13, symbol="diamond"),
            hovertemplate=(
                f"Completed answer · {endpoint['k']} tokens<br>Trained cap {endpoint['probe_k']}"
                f"<br>Layer {endpoint['layer']}<br>Estimated risk %{{y:.3f}}<extra></extra>"
            ),
        )
    chart_base(fig, 305)
    fig.add_hline(y=cutoff, line_color="#83958C", line_width=1, line_dash="dot")
    ticks = [m["k"] for m in marks]
    if endpoint and endpoint["k"] not in ticks:
        ticks.append(endpoint["k"])
    fig.update_xaxes(title_text="Answer tokens observed", tickvals=ticks, range=[0, ticks[-1] * 1.07 + 0.5])
    fig.update_yaxes(title_text="Selected-layer risk")
    return fig


@st.cache_resource(show_spinner=False)
def read_bank(path, version):
    # A retrained bundle must invalidate the Streamlit process cache.
    return ProbeBank.load(Path(path))


@st.cache_resource(show_spinner=False)
def inference_resource():
    from engine import QwenEngine

    return QwenEngine(), threading.Lock()


def live_scores(slot, run):
    marks = run["marks"]
    if not marks:
        message = "A score appears when Qwen reaches the first trained answer prefix."
        if run["status"] == "finished":
            message = "Generation ended before the first trained answer prefix."
        with slot.container():
            empty_box("No measured prefix", message)
        return
    endpoint = run.get("endpoint") if run["status"] == "finished" else None
    mark = endpoint or marks[-1]
    cutoff = run["cutoff"]
    first_flag = next((m for m in marks if m["precompletion"] and m["risk"] > cutoff), None)
    chart_key = f'{run["id"]}-{mark["k"]}-{run["status"]}'
    with slot.container():
        score_summary(mark, run["status"] == "finished")
        if endpoint:
            st.caption(
                f'Qwen ended its answer at {mark["k"]} tokens. The final estimate uses all {mark["k"]} '
                f'tokens with the probe trained on the first ≤{mark["probe_k"]} tokens of each answer.'
            )
        elif run["status"] == "finished" and run["count"] > mark["k"]:
            st.caption(f'The answer contains {run["count"]} emitted tokens. The final estimate covers its first {mark["k"]} tokens, the last trained checkpoint reached.')
        if first_flag:
            st.markdown(
                f'**First pre-completion flag at token {first_flag["k"]}.** '
                f'The selected layer scored {first_flag["risk"]:.3f}, above the display cutoff of {cutoff:.2f}.'
            )
        else:
            st.caption(f'No observed pre-completion checkpoint has crossed the {cutoff:.2f} display cutoff.')
        st.caption("Scores range from 0 to 1. Higher values indicate stronger probe evidence for hallucination. These estimates are uncalibrated.")
        left, right = st.columns([1.25, 1], gap="large")
        with left:
            st.markdown("#### Risk by layer")
            st.caption(f'First {mark["k"]} answer tokens · Amber marks the validation-selected layer.')
            st.plotly_chart(layer_chart(mark), theme=None, key="layers-" + chart_key)
        with right:
            st.markdown("#### Prefix history")
            legend = " The amber diamond marks the completed-answer estimate." if endpoint else ""
            st.caption(f"Dots mark measured checkpoints. The dotted line marks the {cutoff:.2f} cutoff." + legend)
            st.plotly_chart(trace_chart(marks, endpoint, cutoff), theme=None, key="trace-" + chart_key)
        st.markdown("#### Layer-by-prefix heatmap")
        st.caption("Each column appears when Qwen reaches a trained prefix. Diamonds mark the layers selected on validation.")
        st.plotly_chart(prefix_heatmap(marks), theme=None, key="heatmap-" + chart_key)
        if run["status"] == "finished":
            with st.expander("Inspect all 28 layer scores"):
                table = {"Layer": list(range(1, 29))}
                for recorded in marks:
                    table[f'{recorded["k"]} token prefix'] = recorded["scores"]
                if endpoint:
                    table[f'Completed · {endpoint["k"]} tokens'] = endpoint["scores"]
                st.dataframe(table, hide_index=True)


def render_answer(slot, run, active=False):
    count = run["count"]
    status = {"running": "Generating", "finished": "Generation ended",
              "interrupted": "Generation interrupted", "error": "Generation stopped"}[run["status"]]
    if run["status"] == "finished":
        status = {"eos": "End of sequence", "token_budget": "Token limit reached",
                  "context_limit": "Context limit reached"}.get(run.get("end_reason"), status)
    device = f' · {html.escape(str(run["device"]))}' if run.get("device") else ""
    text = html.escape(run["answer"])
    if not text:
        text = "Waiting for the first answer token…" if active else "No answer text was emitted."
    slot.markdown(
        f'<div class="hs-status">{status} · {count} answer token{"s" if count != 1 else ""}{device}</div>'
        f'<div class="hs-answer"><p>{text}</p></div>', unsafe_allow_html=True,
    )


def generation_panel(bank):
    with st.form("run_detection"):
        left, right, threshold = st.columns([3.6, 1.15, 1])
        question = left.text_area(
            "Question for Qwen", value="Why does the Moon have phases?",
            height=78, max_chars=4000,
        )
        max_tokens = right.number_input("Answer token limit", min_value=1, max_value=128, value=24, step=1)
        cutoff = threshold.number_input(
            "Flag cutoff", min_value=0.0, max_value=1.0, value=0.5, step=0.05, format="%.2f",
            help="Flag a pre-completion prefix when its selected-layer score exceeds this value. "
                 "The default is the logistic decision boundary. Changing it changes only the displayed flag.",
        )
        submitted = st.form_submit_button("Generate and inspect", type="primary", disabled=bank is None)
    if bank is not None:
        st.caption("Trained answer prefixes (tokens) · " + "  /  ".join(str(k) for k in bank.prefixes))

    if submitted and not question.strip():
        st.warning("Enter a question to start generation.")
        submitted = False
    if submitted:
        st.session_state["latest_run"] = {
            "id": uuid.uuid4().hex, "question": question.strip(), "count": 0, "answer": "",
            "marks": [], "endpoint": None, "end_reason": None, "cutoff": cutoff,
            "status": "running", "device": "", "error": "", "training_dtype": None, "inference_dtype": None,
        }
    run = st.session_state.get("latest_run")
    if not run:
        empty_box("Ready for a question" if bank is not None else "Waiting for trained probes",
                  "Generate an answer to see its text, layer scores and prefix history."
                  if bank is not None else "The live view becomes available after the training bundle is saved.")
        return
    st.subheader("Generated answer")
    st.text(run["question"])
    answer_slot, score_slot = st.empty(), st.empty()
    if submitted:
        render_answer(answer_slot, run, active=True)
        try:
            with st.spinner("Loading the Qwen checkpoint…"):
                engine, lock = inference_resource()
            for field in ("model_id", "revision", "features_version"):
                if bank.metadata.get(field) != engine.provenance[field]:
                    raise ValueError(f"The training bundle and inference engine disagree on {field}. Refit the probes.")
            run["device"] = engine.device
            run["training_dtype"] = bank.metadata["dtype"]
            run["inference_dtype"] = engine.provenance["dtype"]
            if run["training_dtype"] != run["inference_dtype"]:
                st.caption(
                    f'Activation precision differs for this run. Probe fitting used {run["training_dtype"]} '
                    f'and live inference uses {run["inference_dtype"]}. Small score differences are possible.'
                )
            with st.spinner("Generating answer tokens…"), lock:
                for event in engine.generate(run["question"], max_tokens=int(max_tokens), prefixes=bank.prefixes):
                    run.update(count=event.count, answer=event.text, end_reason=event.end_reason)
                    render_answer(answer_slot, run, active=True)
                    if event.features is not None:
                        record = measure(bank, event.count, event.count, event.features)
                        record["precompletion"] = event.end_reason is None
                        run["marks"].append(record)
                        live_scores(score_slot, run)
                    if event.final_features is not None:
                        run["endpoint"] = measure(bank, event.count, event.final_prefix, event.final_features)
            run["status"] = "finished"
        except Exception as exc:
            run["status"] = "error"
            run["error"] = f"{type(exc).__name__}: {exc}"
    elif run["status"] == "running":
        run["status"] = "interrupted"
    if not submitted and run.get("training_dtype") and run["training_dtype"] != run["inference_dtype"]:
        st.caption(f'Activation precision · Fitting: {run["training_dtype"]} · Live inference: {run["inference_dtype"]}.')
    render_answer(answer_slot, run)
    live_scores(score_slot, run)
    if run["error"]:
        st.error("Generation stopped before completion. Any measurements above cover only the prefixes processed successfully.")
        st.code(run["error"], language=None)


def measure(bank, count, trained_prefix, features):
    scores = bank.score(trained_prefix, features)
    layer = bank.selected_layer(trained_prefix)
    return {"k": count, "probe_k": trained_prefix, "layer": layer,
            "risk": float(scores[layer - 1]), "scores": scores.tolist()}


def evaluation_panel(bank):
    st.subheader("Held-out HaluEval evaluation")
    if bank is None:
        empty_box("Evaluation pending", "Training saves held-out measurements with the fitted probes.")
    else:
        meta = bank.metadata
        counts = meta["counts"]
        sizes = []
        for split, name in (("train", "Training"), ("val", "Validation"), ("test", "Test")):
            split_counts = counts[split]
            sizes.append({
                "Split": name, "Answers": sum(split_counts.values()),
                "Hallucinated": split_counts["0"], "True": split_counts["1"],
            })
        left, right = st.columns([1.3, 1], gap="large")
        with left:
            st.markdown("#### Prefix-specific performance")
            st.caption("Layers are selected on validation AUROC. Test AUROC measures ranking on held-out labeled answers.")
            rows = []
            for k in bank.prefixes:
                metric = meta["metrics"][str(k)]
                row = {
                    "Tokens": k, "Layer": metric["selected_layer"],
                    "Validation AUROC": round(metric["val_auroc"], 3),
                    "Test AUROC": round(metric["test_auroc"], 3),
                }
                if "test_auroc_ci95" in metric:
                    lo, hi = metric["test_auroc_ci95"]
                    row["Test 95% CI"] = f"{lo:.3f}–{hi:.3f}"
                row["Test balanced accuracy"] = round(metric["test_balanced_accuracy"], 3)
                rows.append(row)
            st.dataframe(rows, hide_index=True)
            if "Test 95% CI" in rows[0]:
                st.caption("Intervals use 1,000 class-stratified bootstrap resamples of the test answers.")
        with right:
            st.markdown("#### Examples in this fit")
            st.caption(f'Dataset: {meta["dataset"]} · Seed {meta["seed"]}')
            st.dataframe(sizes, hide_index=True)
        question_only = meta.get("question_only_tfidf")
        if question_only is not None:
            lo, hi = question_only["test_auroc_ci95"]
            st.markdown("#### How much signal comes from the question?")
            st.markdown(
                f'Using only the question text, a TF-IDF baseline scored **{question_only["test_auroc"]:.3f} '
                f'test AUROC** (95% CI {lo:.3f}–{hi:.3f}) and {question_only["val_auroc"]:.3f} validation AUROC. '
                'It uses the same HaluEval splits. Compare it with the prefix scores above to see how much '
                'ranking signal the wording of the question already carries in this sample.'
            )
        st.caption(f'Checkpoint: {meta["model_id"]} · Revision: {meta.get("revision") or "unrecorded"} · Training activations: {meta["dtype"]}')
    with st.expander("How the detector works", expanded=True):
        st.markdown(
            "At each trained prefix, HalluScope averages the hidden states of the observed answer tokens at each of Qwen’s "
            "28 transformer layers. A separate logistic regression for each layer and prefix produces an estimated risk. "
            "The summary uses the layer selected on validation data for that prefix. Between checkpoints, the last measured "
            "prefix stays on screen. When Qwen emits an end-of-sequence token between checkpoints, its completed short answer "
            "can use the longest fitted cap. That probe was trained on the first min(cap, answer length) tokens. "
            "A token or context limit leaves the estimate at the last measured checkpoint."
        )
        st.markdown(
            "The research labels use **0 for hallucinated** and **1 for true**. Probes learn from teacher-forced HaluEval "
            "answers. Question wording and answer style can influence their scores. Performance on freely generated Qwen "
            "answers requires separate evaluation."
        )


def main():
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(
        '<div class="hs-hero"><div class="hs-topline">'
        '<span class="hs-eyebrow">Pre-completion hallucination detection</span>'
        '<span class="hs-architecture">Qwen2.5-1.5B &nbsp; / &nbsp; 28 layers</span></div>'
        '<h1>HalluScope</h1><p>Track hidden-state evidence for hallucination as an answer takes shape.</p></div>',
        unsafe_allow_html=True,
    )
    path = Path(os.environ.get("HALLUSCOPE_BUNDLE", str(DEFAULT_BUNDLE)))
    bank = None
    try:
        stat = path.stat()
        bank = read_bank(str(path), (stat.st_mtime_ns, stat.st_size))
    except FileNotFoundError:
        st.info("No fitted probe bundle was found. Run the HalluScope launcher to complete training, then refresh this page.")
    except Exception as exc:
        st.error("The saved probes could not be loaded. Check the training output and refresh this page.")
        st.code(f"{type(exc).__name__}: {exc}", language=None)
    live, compare, evaluation = st.tabs(["Live detection", "Compare answers", "Evaluation & method"])
    with live:
        generation_panel(bank)
    with compare:
        comparison_panel(bank, inference_resource)
    with evaluation:
        evaluation_panel(bank)


if __name__ == "__main__":
    main()
