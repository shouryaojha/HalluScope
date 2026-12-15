"""Interactive teacher-forced comparison using the same fitted probes as the live view."""

import uuid

import plotly.graph_objects as go
import streamlit as st

from heatmap import prefix_heatmap


QUESTION = "What is the capital of France?"
ANSWER_A = "The capital of France is Paris, the city where the French government is based."
ANSWER_B = "The capital of France is Lyon, the city where the French government is based."
COLORS = {"a": "#087A73", "b": "#AD561D"}


def comparison_figure(result):
    chart = go.Figure()
    positions = set()
    for side, symbol in (("a", "circle"), ("b", "diamond-open")):
        case = result[side]
        label = f"Answer {side.upper()}"
        marks = case["marks"]
        x = [m["k"] for m in marks]
        positions.update(x)
        chart.add_scatter(
            x=x, y=[m["risk"] for m in marks], name=label, mode="lines+markers",
            marker=dict(symbol=symbol, size=10, color=COLORS[side]),
            line=dict(color=COLORS[side], width=2, dash="solid" if side == "a" else "dash"),
            customdata=[m["layer"] for m in marks],
            hovertemplate=label + " · token %{x}<br>Layer %{customdata}<br>Estimated risk %{y:.4f}<extra></extra>",
        )
        endpoint = case["endpoint"]
        if endpoint is not None:
            positions.add(endpoint["k"])
            chart.add_scatter(
                x=[endpoint["k"]], y=[endpoint["risk"]], mode="markers",
                name=label + " endpoint", marker=dict(color=COLORS[side], size=13, symbol="star" if side == "a" else "star-open"),
                hovertemplate=(label + f' · completed answer at {endpoint["k"]} tokens'
                               f'<br>Trained cap {endpoint["probe_k"]} · layer {endpoint["layer"]}'
                               '<br>Estimated risk %{y:.4f}<extra></extra>'),
            )
    divergence = result["first_divergence"]
    if divergence and divergence["position"] <= max(positions):
        chart.add_vline(x=divergence["position"], line_dash="dot", line_width=1.5, line_color="#65746C")
    chart.update_layout(
        height=390, margin=dict(l=70, r=24, t=18, b=92), hovermode="closest",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3, Arial, sans-serif", size=12, color="#173536"),
        legend=dict(orientation="h", yanchor="top", y=-0.28, x=0),
        xaxis=dict(title=dict(text="Observed answer tokens", standoff=8), tickvals=sorted(positions),
                   showgrid=False, automargin=True),
        yaxis=dict(title=dict(text="Estimated hallucination risk", standoff=10), range=[0, 1], dtick=0.25,
                   gridcolor="#DAE3DE", zeroline=False, automargin=True),
    )
    return chart


def render_alignment(result):
    divergence = result["first_divergence"]
    count = result["common_prefix_tokens"]
    if divergence is None:
        st.markdown(f"**Identical token sequences.** Both supplied answers have {count} answer tokens.")
    else:
        token = divergence["position"]
        st.markdown(f"**First token difference at position {token}.** The answers share {count} leading answer tokens.")
        def describe(side):
            token_id = divergence[f"{side}_id"]
            if token_id is None:
                return "end of answer"
            return f'{divergence[f"{side}_text"]!r} (ID {token_id})'
        st.text(f'Answer A  {describe("a")}\nAnswer B  {describe("b")}')
        if not divergence["within_analysis"]:
            st.caption("The first difference falls outside the comparison’s analyzed coverage.")
    if count:
        with st.expander("Shared token prefix"):
            st.text(result["common_prefix_text"])


def render_answer_summary(case, label):
    with st.container(border=True):
        st.markdown("#### " + label)
        st.text(case["answer"])
        final = case["final"]
        st.metric("Final estimated risk", f'{final["risk"]:.3f}')
        st.caption(
            f'Scored {final["k"]} of {case["total_tokens"]} answer tokens · '
            f'Trained cap {final["probe_k"]} · Layer {final["layer"]}'
        )
        if case["truncation_reason"]:
            reason = {"probe_cap": "largest trained prefix", "context_limit": "research context limit"}[case["truncation_reason"]]
            st.caption(f'Qwen read the first {case["analyzed_tokens"]} tokens up to the {reason}.')


def render_comparison(result):
    st.subheader("Measured pair")
    st.text(result["question"])
    if (result["question"], result["a"]["answer"], result["b"]["answer"]) == (QUESTION, ANSWER_A, ANSWER_B):
        st.caption("Prepared illustration · Paris is France’s capital (A). Answer B substitutes Lyon. The probes score both texts independently of this reference fact.")
    left, right = st.columns(2)
    with left:
        render_answer_summary(result["a"], "Answer A")
    with right:
        render_answer_summary(result["b"], "Answer B")
    render_alignment(result)
    st.markdown("#### Risk across observed prefixes")
    st.caption(
        "Hover over a checkpoint for its validation-selected layer and uncalibrated risk score. "
        "Lines connect measurements. A star marks a completed answer scored between checkpoints. "
        "The vertical dotted line marks the first token difference when it is within the plotted range."
    )
    st.plotly_chart(comparison_figure(result), theme=None, key="pair-trajectory-" + result["id"])
    by_k = {side: {m["k"]: m for m in result[side]["marks"]} for side in ("a", "b")}
    shared = sorted(by_k["a"].keys() & by_k["b"].keys())
    same_input = [k for k in shared if k <= result["common_prefix_tokens"]]
    if same_input:
        largest_gap = max(
            abs(a_score - b_score)
            for k in same_input
            for a_score, b_score in zip(by_k["a"][k]["scores"], by_k["b"][k]["scores"])
        )
        ks = ", ".join(map(str, same_input))
        st.caption(f"Identical input at k = {ks}. Across all 28 layers, the largest absolute score difference was {largest_gap:.6f}.")
    divergence = result["first_divergence"]
    if divergence:
        first = next((k for k in shared if k >= divergence["position"]), None)
        if first is None:
            st.caption("No shared measured checkpoint reaches the first token difference.")
        else:
            st.caption(
                f'The first matching checkpoint at or after the token difference is {first} tokens. '
                f'Answer A scores {by_k["a"][first]["risk"]:.4f} and answer B scores {by_k["b"][first]["risk"]:.4f}.'
            )
    rows = []
    for k in shared:
        a, b = by_k["a"][k], by_k["b"][k]
        rows.append({"Answer tokens": k, "Selected layer": a["layer"], "A risk": a["risk"],
                     "B risk": b["risk"], "B minus A": b["risk"] - a["risk"]})
    st.markdown("#### Scores at matching checkpoints")
    risk_cols = ("A risk", "B risk", "B minus A")
    st.dataframe(rows, hide_index=True, column_config={col: st.column_config.NumberColumn(format="%.4f") for col in risk_cols})
    with st.expander("Inspect all 28 layers for both answers"):
        st.caption("Diamonds mark the validation-selected layer at each measured prefix. Both charts use the same 0–1 scale.")
        for panel, side in zip(st.columns(2), ("a", "b")):
            with panel:
                st.markdown(f"#### Answer {side.upper()}")
                st.plotly_chart(prefix_heatmap(result[side]["marks"]), theme=None,
                                key=f'pair-layers-{side}-{result["id"]}')
    if result["training_dtype"] != result["dtype"]:
        st.caption(f'Activation precision · Probe fitting: {result["training_dtype"]} · This comparison: {result["dtype"]}')


def comparison_panel(bank, inference_resource):
    st.subheader("Qwen reading supplied answers")
    st.caption("The prepared pair changes the proposed capital from Paris to Lyon. Edit the question or either answer to test another pair.")
    with st.form("supplied_answer_comparison"):
        question = st.text_input("Shared question", QUESTION, max_chars=4000, key="comparison_question")
        left, right = st.columns(2)
        answer_a = left.text_area("Answer A", ANSWER_A, height=92, max_chars=6000, key="comparison_a")
        answer_b = right.text_area("Answer B", ANSWER_B, height=92, max_chars=6000, key="comparison_b")
        submitted = st.form_submit_button("Compare supplied answers", type="primary", disabled=bank is None)
    if bank is None:
        st.info("Comparison becomes available when the fitted probe bundle is ready.")
        return
    if submitted:
        st.session_state.pop("comparison_result", None)
        question = question.strip()
        if not question or not answer_a.strip() or not answer_b.strip():
            st.warning("Enter a question and both answers to run a comparison.")
            return
        try:
            with st.spinner("Qwen is reading the supplied answers…"):
                engine, lock = inference_resource()
                with lock:
                    result = engine.compare_answers(question, answer_a, answer_b, bank)
            result.update(id=uuid.uuid4().hex, question=question, device=engine.device,
                          dtype=engine.provenance["dtype"], training_dtype=bank.metadata["dtype"])
            st.session_state["comparison_result"] = result
        except Exception as exc:
            st.error("Qwen could not complete this comparison.")
            st.code(f"{type(exc).__name__}: {exc}", language=None)
            return
    result = st.session_state.get("comparison_result")
    if result is not None:
        render_comparison(result)
    else:
        st.caption("Run the comparison to measure how each supplied answer scores. Either answer can receive the higher estimate.")
