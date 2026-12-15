"""Layer-wise risk at the exact answer prefixes observed in a run."""
import numpy as np
import plotly.graph_objects as go

from engine import RESEARCH_PREFIXES
from probes import N_LAYERS


def prefix_heatmap(marks):
    """Plot marks containing k, layer (one-based) and 28 uncalibrated scores."""
    checkpoints = sorted(
        (m for m in marks if m["k"] in RESEARCH_PREFIXES and m.get("probe_k", m["k"]) == m["k"]),
        key=lambda m: m["k"],
    )
    prefixes = [str(m["k"]) for m in checkpoints]
    layers = list(range(1, N_LAYERS + 1))
    fig = go.Figure()
    if checkpoints:
        scores = np.asarray([m["scores"] for m in checkpoints], dtype=float)
        selected = [m["layer"] for m in checkpoints]
        if (len(set(prefixes)) != len(prefixes) or any(n not in layers for n in selected)
                or scores.shape != (len(checkpoints), N_LAYERS) or not np.isfinite(scores).all()
                or scores.min() < 0 or scores.max() > 1):
            raise ValueError("Each checkpoint needs one selected layer and 28 finite scores in [0, 1].")

        fig.add_trace(go.Heatmap(
            x=prefixes, y=layers, z=scores.T.tolist(), zmin=0, zmax=1, zauto=False,
            colorscale=[[0, "#17645D"], [.25, "#91C3AF"], [.5, "#F2EFE0"],
                        [.75, "#E4A55E"], [1, "#A44821"]],
            xgap=1, ygap=1, zsmooth=False,
            colorbar=dict(title=dict(text="Risk"), thickness=10, len=0.7, x=1.015,
                          tickvals=[0, .25, .5, .75, 1], tickformat=".2f", outlinewidth=0),
            hovertemplate="Prefix %{x} tokens<br>Layer %{y}<br>Estimated risk %{z:.3f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=prefixes, y=selected, mode="markers", name="Selected layer",
            marker=dict(symbol="diamond", color="#173536", size=9,
                        line=dict(color="white", width=1.5)),
            customdata=[float(scores[i, layer-1]) for i, layer in enumerate(selected)],
            hovertemplate=("Prefix %{x} tokens<br>Layer %{y} · validation-selected"
                           "<br>Estimated risk %{customdata:.3f}<extra></extra>"),
        ))
    fig.update_layout(
        height=620, margin=dict(l=50, r=65, t=38, b=52),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3, Arial, sans-serif", size=12, color="#173536"),
        hoverlabel=dict(bgcolor="#173536", font_color="white"),
        showlegend=bool(checkpoints),
        legend=dict(orientation="h", x=0, y=1.015, yanchor="bottom", font_size=11),
        xaxis=dict(title="Answer tokens observed", type="category", categoryorder="array",
                   categoryarray=prefixes, tickmode="array", tickvals=prefixes, ticktext=prefixes,
                   showgrid=False, zeroline=False, fixedrange=True, automargin=True),
        yaxis=dict(title="Transformer layer", tickmode="array", tickvals=layers,
                   range=[N_LAYERS + .5, .5], showgrid=False, zeroline=False,
                   tickfont_size=11, fixedrange=True, automargin=True),
    )
    return fig
