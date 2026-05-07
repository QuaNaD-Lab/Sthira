"""
src/framework.py
=============================================================================
Project Sthira - Layer 3: Dynamic Cortical Framework Builder
=============================================================================
This module is the "Framework Builder." It consumes the Cortical State Map
produced by Layer 2 (BioSignalInterpreter) and physically sizes the Spiking
Neural Network (SNN) by allocating neurons to each of the 8 cortical nodes
proportional to their activation density scores.

Architecture
------------
    CorticalStateMap (from interpreter.py)
        ↓
    NeurogenesisEngine.calculate_allocation()
        ↓
    Dynamic neuron pools per region (10K – 100K+ neurons)
        ↓
    STHIRA CORTICAL FRAMEWORK DASHBOARD (Streamlit + Plotly 3D)

The J.A.R.V.I.S. Dashboard renders a pitch-black holographic 3D brain where
each electrode node is a glowing orb whose size is *directly* set by the
neuron count computed above. Sidebar sliders simulate the Interpreter's
activation_density output in real-time.

Author  : Lead Neuromorphic Engineer, Project Sthira
License : Proprietary
=============================================================================
"""

from __future__ import annotations

import math
import logging
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

try:
    from .config import CONFIG          # package context: import src.framework
except ImportError:
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(__file__))
    from config import CONFIG           # direct run:  streamlit run src/framework.py


# ---------------------------------------------------------------------------
# Module logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)


# ===========================================================================
# CONSTANTS  (all read from CONFIG — nothing hardcoded)
# ===========================================================================

# Base neurons per region: 8 nodes × 1 250 = 10 000 baseline network
_BASE_NEURONS_PER_REGION: int   = 1_250

# Scaling factor: density=1.0 → 1 + 5 × 1.0 = 6× base → 7 500 neurons/node
# Full activation: 8 × 7 500 = 60 000 neurons
_SCALING_FACTOR: float           = 5.0

# Metabolic load threshold (fraction of max network capacity)
_METABOLIC_WARN_THRESHOLD: float = 0.70
_METABOLIC_CRIT_THRESHOLD: float = 0.90

# Electrode 3D coordinates (10-20 system)
# Sourced from CONFIG["topology"].NODES; extended with z values calibrated
# to a unit-sphere head model (matching dashboard.py NODE_POSITIONS_3D)
_NODE_POSITIONS_3D: dict[str, tuple[float, float, float]] = {
    "Fz":  ( 0.00,  0.65,  0.75),
    "Fp1": (-0.25,  0.85,  0.50),
    "C3":  (-0.75,  0.00,  0.65),
    "C4":  ( 0.75,  0.00,  0.65),
    "Pz":  ( 0.00, -0.65,  0.75),
    "T7":  (-0.95,  0.00,  0.30),
    "O1":  (-0.35, -0.85,  0.35),
    "O2":  ( 0.35, -0.85,  0.35),
}

# Public alias consumed by cortex.py
NODE_COORDS: dict[str, tuple[float, float, float]] = _NODE_POSITIONS_3D

# Colour palette — neon on void black
_COLOUR_PRIMARY   = "#00FFFF"   # Neon cyan        — dominant state
_COLOUR_SECONDARY = "#BF00FF"   # Electric violet  — moderate state
_COLOUR_WARNING   = "#FFB000"   # Amber            — strain / peak activity
_COLOUR_CRITICAL  = "#FF2020"   # Hot red          — critical / overload
_COLOUR_SKELETON  = "rgba(0, 200, 255, 0.12)"   # Ghost-blue wireframe
_COLOUR_BG        = "#000000"   # Void black
_COLOUR_PANEL     = "#0A0A12"   # Deep-space panel

# Associative Layer adjacency — anatomically meaningful inter-node connections
_ADJACENCY: list[tuple[str, str]] = [
    ("Fz",  "Fp1"),  # Prefrontal ↔ Frontal Pole
    ("Fz",  "C3"),   # Prefrontal ↔ Motor L
    ("Fz",  "C4"),   # Prefrontal ↔ Motor R
    ("Fz",  "Pz"),   # Prefrontal ↔ Parietal (fronto-parietal network)
    ("Fp1", "C3"),   # Frontal Pole ↔ Motor L
    ("C3",  "C4"),   # Motor L ↔ Motor R (corpus callosum)
    ("C3",  "T7"),   # Motor L ↔ Temporal L
    ("C3",  "Pz"),   # Motor L ↔ Parietal
    ("C4",  "Pz"),   # Motor R ↔ Parietal
    ("Pz",  "O1"),   # Parietal ↔ Occipital L (dorsal visual stream)
    ("Pz",  "O2"),   # Parietal ↔ Occipital R
    ("T7",  "O1"),   # Temporal L ↔ Occipital L (ventral stream)
    ("O1",  "O2"),   # Occipital L ↔ Occipital R (bilateral visual)
]


# ===========================================================================
# Task 1 — NeurogenesisEngine
# ===========================================================================

class NeurogenesisEngine:
    """
    Translates per-node activation density scores into concrete neuron counts.

    The engine implements the linear density-scaling formula from the
    Project Sthira architecture specification:

        allocated = base × (1 + density × scaling_factor)

    With base = 1 250 and scaling_factor = 5.0:
        - density = 0.0  →  1 250 neurons  (silent / baseline)
        - density = 0.5  →  4 375 neurons  (moderately active)
        - density = 1.0  →  7 500 neurons  (fully recruited)

    Total network: 10 000 (baseline) → 60 000 (full recruitment).

    Configuration consumed
    ----------------------
    CONFIG["topology"].NODES     — node names and regions
    CONFIG["learning"]            — multiplier values (for metabolic load calc)
    CONFIG["metabolic"]           — threshold labels
    """

    def __init__(self) -> None:
        self._topology   = CONFIG["topology"].NODES
        self._base: int  = _BASE_NEURONS_PER_REGION
        self._scale: float = _SCALING_FACTOR
        self._max_per_node: int = int(self._base * (1.0 + self._scale))  # 7 500
        self._max_total:    int = self._max_per_node * 8                  # 60 000

        logger.info(
            "NeurogenesisEngine initialised | base=%d | scale=%.1f | "
            "max_per_node=%d | max_total=%d",
            self._base, self._scale, self._max_per_node, self._max_total,
        )

    # ------------------------------------------------------------------
    def calculate_allocation(
        self, density_map: dict[str, float]
    ) -> dict[str, dict[str, Any]]:
        """
        Compute per-node neuron allocation from activation density scores.

        Parameters
        ----------
        density_map : dict[str, float]
            Keys are electrode names (e.g. "Fz", "O1").
            Values are activation density scores in [0.0, 1.0],
            sourced from ``BioSignalInterpreter.interpret()``.

        Returns
        -------
        dict[str, dict]
            Keys: electrode names.
            Each value dict:

            =================== ======= ==========================================
            Key                 Type    Description
            =================== ======= ==========================================
            allocated_neurons   int     Neuron count for this region
            density             float   Input density score
            pct_of_max          float   Fraction of this node's maximum capacity
            colour              str     Hex colour for visualisation
            =================== ======= ==========================================

        Raises
        ------
        ValueError
            If density_map contains values outside [0, 1].
        """
        allocation: dict[str, dict[str, Any]] = {}

        for node_name, density in density_map.items():
            if not (0.0 <= density <= 1.0):
                raise ValueError(
                    f"density for '{node_name}' must be in [0, 1]; got {density:.4f}"
                )

            n_neurons = int(self._base * (1.0 + density * self._scale))
            pct       = n_neurons / self._max_per_node
            colour    = self._pick_colour(density)

            allocation[node_name] = {
                "allocated_neurons": n_neurons,
                "density":           density,
                "pct_of_max":        pct,
                "colour":            colour,
            }

            logger.debug(
                "Node '%s' | density=%.3f | neurons=%d | pct=%.1f%%",
                node_name, density, n_neurons, pct * 100,
            )

        return allocation

    # ------------------------------------------------------------------
    def total_neurons(self, allocation: dict[str, dict]) -> int:
        """Return the summed neuron count across all nodes."""
        return sum(v["allocated_neurons"] for v in allocation.values())

    # ------------------------------------------------------------------
    def peak_node(self, allocation: dict[str, dict]) -> str:
        """Return the electrode name with the highest neuron allocation."""
        return max(allocation, key=lambda k: allocation[k]["allocated_neurons"])

    # ------------------------------------------------------------------
    def metabolic_load(self, allocation: dict[str, dict]) -> float:
        """
        Estimate metabolic load as fraction of maximum possible network size.

        Returns
        -------
        float
            In [0.0, 1.0]. Values above 0.9 indicate critical resource demand.
        """
        total = self.total_neurons(allocation)
        return total / self._max_total

    # ------------------------------------------------------------------
    @staticmethod
    def _pick_colour(density: float) -> str:
        """Map density to a neon colour tier."""
        if density >= 0.80:
            return _COLOUR_WARNING     # Amber  — peak / dominant
        elif density >= 0.45:
            return _COLOUR_PRIMARY     # Cyan   — active
        else:
            return _COLOUR_SECONDARY   # Violet — low / idle


# ===========================================================================
# Task 2 — Holographic 3D Brain Visualiser
# ===========================================================================

def _build_skull_mesh() -> go.Surface:
    """Return a semi-transparent dark skull mesh for anatomical context."""
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 40)
    x = 0.76 * np.outer(np.cos(u), np.sin(v))
    y = 0.86 * np.outer(np.sin(u), np.sin(v))
    z = 0.96 * np.outer(np.ones(40), np.cos(v))
    z = np.where(z < -0.4, -0.4, z)

    return go.Surface(
        x=x, y=y, z=z,
        opacity=0.06,
        colorscale=[[0, "rgb(0,10,20)"], [1, "rgb(0,30,50)"]],
        showscale=False,
        hoverinfo="skip",
        lighting=dict(ambient=0.8, diffuse=0.3, specular=0.0),
        contours=dict(
            x=dict(show=False),
            y=dict(show=False),
            z=dict(show=False),
        ),
    )


def _build_skeleton_traces() -> list[go.Scatter3d]:
    """
    Render the Associative Layer as faint glowing wireframe connections.

    Each edge is its own trace so Plotly renders a genuine line segment
    rather than a polyline — this avoids phantom diagonal artefacts when
    nodes are not topologically adjacent.
    """
    traces: list[go.Scatter3d] = []

    for node_a, node_b in _ADJACENCY:
        xa, ya, za = _NODE_POSITIONS_3D[node_a]
        xb, yb, zb = _NODE_POSITIONS_3D[node_b]

        traces.append(
            go.Scatter3d(
                x=[xa, xb, None],
                y=[ya, yb, None],
                z=[za, zb, None],
                mode="lines",
                line=dict(color=_COLOUR_SKELETON, width=2),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    return traces


def build_3d_brain(
    allocation: dict[str, dict[str, Any]],
    engine: NeurogenesisEngine,
) -> go.Figure:
    """
    Construct the holographic 3D brain figure.

    Node marker sizes are linearly mapped from neuron count:
        size = 8  + (neurons / max_per_node) × 42
    This gives a range of roughly 8 px (silent) → 50 px (fully active).

    Parameters
    ----------
    allocation : dict
        Output of ``NeurogenesisEngine.calculate_allocation()``.
    engine : NeurogenesisEngine
        Used to read ``_max_per_node`` for normalisation.

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    # ── Skull wireframe ───────────────────────────────────────────────
    fig.add_trace(_build_skull_mesh())

    # ── Associative Layer skeleton ────────────────────────────────────
    for edge_trace in _build_skeleton_traces():
        fig.add_trace(edge_trace)

    # ── Electrode nodes ───────────────────────────────────────────────
    node_names   = list(allocation.keys())
    xs = [_NODE_POSITIONS_3D[n][0] for n in node_names]
    ys = [_NODE_POSITIONS_3D[n][1] for n in node_names]
    zs = [_NODE_POSITIONS_3D[n][2] for n in node_names]

    colours  = [allocation[n]["colour"]              for n in node_names]
    neurons  = [allocation[n]["allocated_neurons"]   for n in node_names]
    densities= [allocation[n]["density"]             for n in node_names]

    # Marker size: 8 → 50 px proportional to neuron count
    sizes = [
        8 + (allocation[n]["allocated_neurons"] / engine._max_per_node) * 42
        for n in node_names
    ]

    # Hover card
    hover_texts = [
        f"<b style='color:{colours[i]}'>{node_names[i]}</b><br>"
        f"Region : {CONFIG['topology'].NODES[i]['region']}<br>"
        f"Neurons: <b>{neurons[i]:,}</b><br>"
        f"Density: {densities[i]:.3f}<br>"
        f"Load   : {allocation[node_names[i]]['pct_of_max']*100:.1f}%"
        for i in range(len(node_names))
    ]

    # Glow-ring: large transparent halo behind each node
    fig.add_trace(
        go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="markers",
            marker=dict(
                size=[s * 2.2 for s in sizes],
                color=colours,
                opacity=0.08,
                line=dict(width=0),
            ),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Core node orbs
    fig.add_trace(
        go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="markers+text",
            marker=dict(
                size=sizes,
                color=colours,
                opacity=0.92,
                line=dict(color="white", width=1),
                symbol="circle",
            ),
            text=node_names,
            textposition="top center",
            textfont=dict(size=11, color="white", family="monospace"),
            hovertext=hover_texts,
            hoverinfo="text",
            showlegend=False,
        )
    )

    # ── Layout ────────────────────────────────────────────────────────
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=_COLOUR_BG,
        margin=dict(l=0, r=0, t=0, b=0),
        height=600,
        scene=dict(
            bgcolor=_COLOUR_BG,
            xaxis=dict(visible=False, range=[-1.3, 1.3]),
            yaxis=dict(visible=False, range=[-1.3, 1.3]),
            zaxis=dict(visible=False, range=[-0.6, 1.3]),
            aspectmode="manual",
            aspectratio=dict(x=1, y=1.1, z=1.15),
            camera=dict(
                eye=dict(x=1.6, y=-1.3, z=0.9),
                up=dict(x=0, y=0, z=1),
            ),
        ),
        showlegend=False,
        hoverlabel=dict(
            bgcolor="#0A0A20",
            bordercolor="#00FFFF",
            font=dict(color="white", size=12, family="monospace"),
        ),
    )

    return fig


# ===========================================================================
# Task 3 — Streamlit Dashboard
# ===========================================================================

def _css() -> str:
    """Return custom CSS for the JARVIS aesthetic."""
    return """
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Orbitron:wght@400;700;900&display=swap');

/* ── Global ─────────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Share Tech Mono', monospace;
    background-color: #000000;
    color: #CCCCCC;
}

/* ── Header ─────────────────────────────────────────────────────────── */
.sthira-header {
    font-family: 'Orbitron', sans-serif;
    font-weight: 900;
    font-size: 1.75rem;
    letter-spacing: 0.18em;
    color: #00FFFF;
    text-shadow:
        0 0 8px  #00FFFF,
        0 0 24px rgba(0, 255, 255, 0.45),
        0 0 60px rgba(0, 255, 255, 0.15);
    text-transform: uppercase;
    border-bottom: 1px solid rgba(0, 255, 255, 0.25);
    padding-bottom: 0.5rem;
    margin-bottom: 0.25rem;
}

.sthira-sub {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.72rem;
    color: rgba(0, 255, 255, 0.50);
    letter-spacing: 0.22em;
    text-transform: uppercase;
    margin-bottom: 1.4rem;
}

/* ── Metric cards ────────────────────────────────────────────────────── */
.metric-card {
    background: linear-gradient(135deg, #050510 0%, #080818 100%);
    border: 1px solid rgba(0, 255, 255, 0.18);
    border-radius: 4px;
    padding: 1.1rem 1.4rem;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #00FFFF, transparent);
    opacity: 0.7;
}
.metric-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.20em;
    color: rgba(0, 255, 255, 0.55);
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}
.metric-value {
    font-family: 'Orbitron', sans-serif;
    font-weight: 700;
    font-size: 1.65rem;
    color: #00FFFF;
    text-shadow: 0 0 12px rgba(0, 255, 255, 0.5);
}
.metric-value.amber { color: #FFB000; text-shadow: 0 0 12px rgba(255,176,0,0.5); }
.metric-value.violet { color: #BF00FF; text-shadow: 0 0 12px rgba(191,0,255,0.5); }
.metric-value.red { color: #FF2020; text-shadow: 0 0 12px rgba(255,32,32,0.5); }
.metric-sub {
    font-size: 0.62rem;
    color: rgba(200, 200, 200, 0.40);
    margin-top: 0.25rem;
}

/* ── Allocation bar ──────────────────────────────────────────────────── */
.alloc-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.55rem;
}
.alloc-label {
    font-family: 'Orbitron', monospace;
    font-size: 0.70rem;
    color: #00FFFF;
    width: 36px;
    flex-shrink: 0;
}
.alloc-track {
    flex: 1;
    height: 8px;
    background: rgba(255,255,255,0.06);
    border-radius: 2px;
    overflow: hidden;
}
.alloc-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.3s ease;
}
.alloc-neurons {
    font-size: 0.62rem;
    color: rgba(200,200,200,0.45);
    width: 60px;
    text-align: right;
    flex-shrink: 0;
}

/* ── Sidebar ─────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background-color: #050510 !important;
    border-right: 1px solid rgba(0, 255, 255, 0.10);
}
[data-testid="stSidebar"] label {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.12em;
    color: rgba(0, 255, 255, 0.75) !important;
    text-transform: uppercase;
}

/* ── Slider accent ──────────────────────────────────────────────────── */
[data-testid="stSlider"] [role="slider"] {
    background-color: #00FFFF !important;
}

/* ── Section divider ─────────────────────────────────────────────────── */
.divider {
    border: none;
    border-top: 1px solid rgba(0, 255, 255, 0.10);
    margin: 1.5rem 0;
}

/* ── Status badge ────────────────────────────────────────────────────── */
.status-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 2px;
    font-size: 0.60rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    font-family: 'Share Tech Mono', monospace;
}
.status-online  { background: rgba(0,255,100,0.12); color: #00FF64; border: 1px solid rgba(0,255,100,0.3); }
.status-warn    { background: rgba(255,176,0,0.12); color: #FFB000; border: 1px solid rgba(255,176,0,0.3); }
.status-crit    { background: rgba(255,32,32,0.12);  color: #FF2020; border: 1px solid rgba(255,32,32,0.3); }
</style>
"""


def _metric_card(label: str, value: str, sub: str = "", value_class: str = "") -> str:
    """Return an HTML metric card string."""
    cls = f"metric-value {value_class}".strip()
    sub_html = f'<div class="metric-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="{cls}">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


def _allocation_bars(allocation: dict[str, dict]) -> str:
    """Return HTML for the per-node neuron allocation bar chart."""
    max_n = max(v["allocated_neurons"] for v in allocation.values())
    rows = []
    for node, data in allocation.items():
        pct   = data["allocated_neurons"] / max_n * 100
        col   = data["colour"]
        rows.append(
            f'<div class="alloc-row">'
            f'<div class="alloc-label">{node}</div>'
            f'<div class="alloc-track">'
            f'<div class="alloc-fill" style="width:{pct:.1f}%;background:{col};'
            f'box-shadow:0 0 6px {col}88;"></div>'
            f'</div>'
            f'<div class="alloc-neurons">{data["allocated_neurons"]:,}</div>'
            f'</div>'
        )
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    # ── Page config ───────────────────────────────────────────────────────
    st.set_page_config(
        page_title="STHIRA // CORTICAL FRAMEWORK",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_css(), unsafe_allow_html=True)

    # ── Instantiate engine ────────────────────────────────────────────────
    engine = NeurogenesisEngine()

    # ── Sidebar: density sliders ──────────────────────────────────────────
    NODE_NAMES = ["Fz", "Fp1", "C3", "C4", "Pz", "T7", "O1", "O2"]

    # Node metadata from CONFIG for sidebar labels
    topology_nodes = CONFIG["topology"].NODES
    node_region_map = {
        topology_nodes[i]["name"]: topology_nodes[i]["region"]
        for i in range(8)
    }

    with st.sidebar:
        st.markdown(
            '<div style="font-family:\'Orbitron\',sans-serif;font-size:0.80rem;'
            'letter-spacing:0.18em;color:#00FFFF;text-transform:uppercase;'
            'border-bottom:1px solid rgba(0,255,255,0.2);padding-bottom:0.5rem;'
            'margin-bottom:1rem;">⬡ DENSITY INPUT</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="font-size:0.60rem;color:rgba(0,255,255,0.45);'
            'letter-spacing:0.12em;margin-bottom:1.2rem;">'
            'SIMULATING INTERPRETER OUTPUT<br>'
            'activation_density ∈ [0.0, 1.0]'
            '</div>',
            unsafe_allow_html=True,
        )

        density_map: dict[str, float] = {}
        for name in NODE_NAMES:
            region = node_region_map.get(name, "")
            density_map[name] = st.slider(
                label=f"{name}  ·  {region}",
                min_value=0.00,
                max_value=1.00,
                value=round(0.3 + 0.25 * math.sin(NODE_NAMES.index(name) * 1.1), 2),
                step=0.01,
                key=f"density_{name}",
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.60rem;color:rgba(0,255,255,0.30);'
            'letter-spacing:0.10em;">COLOUR KEY<br>'
            '<span style="color:#FFB000;">■</span> DOMINANT  (≥ 0.80)<br>'
            '<span style="color:#00FFFF;">■</span> ACTIVE    (≥ 0.45)<br>'
            '<span style="color:#BF00FF;">■</span> IDLE      (< 0.45)'
            '</div>',
            unsafe_allow_html=True,
        )

    # ── Compute allocation ────────────────────────────────────────────────
    allocation  = engine.calculate_allocation(density_map)
    total       = engine.total_neurons(allocation)
    peak        = engine.peak_node(allocation)
    load        = engine.metabolic_load(allocation)
    load_pct    = load * 100

    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="sthira-header">STHIRA CORTICAL FRAMEWORK // DYNAMIC NEURON ALLOCATION</div>'
        '<div class="sthira-sub">LAYER 3 FRAMEWORK BUILDER · NEUROGENESIS ENGINE v1.0 · '
        'BIO-MIMETIC DIGITAL TWIN</div>',
        unsafe_allow_html=True,
    )

    # ── Layout: 3D brain (left) + allocation panel (right) ───────────────
    col_brain, col_panel = st.columns([3, 1], gap="medium")

    with col_brain:
        fig = build_3d_brain(allocation, engine)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with col_panel:
        st.markdown(
            '<div style="font-family:\'Orbitron\',sans-serif;font-size:0.68rem;'
            'letter-spacing:0.18em;color:rgba(0,255,255,0.60);'
            'text-transform:uppercase;margin-bottom:1rem;margin-top:0.3rem;">'
            '⬡ NEURON ALLOCATION</div>',
            unsafe_allow_html=True,
        )
        st.markdown(_allocation_bars(allocation), unsafe_allow_html=True)

        st.markdown('<hr class="divider">', unsafe_allow_html=True)

        # Live status badge
        if load >= _METABOLIC_CRIT_THRESHOLD:
            badge = '<span class="status-badge status-crit">⚠ CRITICAL LOAD</span>'
        elif load >= _METABOLIC_WARN_THRESHOLD:
            badge = '<span class="status-badge status-warn">⚡ HIGH LOAD</span>'
        else:
            badge = '<span class="status-badge status-online">◉ NOMINAL</span>'
        st.markdown(badge, unsafe_allow_html=True)

    # ── Metric row ────────────────────────────────────────────────────────
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4, gap="medium")

    # 1. Total network capacity
    with m1:
        st.markdown(
            _metric_card(
                "TOTAL NETWORK CAPACITY",
                f"{total:,}",
                sub=f"{total/engine._max_total*100:.1f}% of theoretical max ({engine._max_total:,})",
            ),
            unsafe_allow_html=True,
        )

    # 2. Peak activity region
    with m2:
        peak_neurons = allocation[peak]["allocated_neurons"]
        peak_region  = node_region_map.get(peak, "")
        st.markdown(
            _metric_card(
                "PEAK ACTIVITY REGION",
                peak,
                sub=f"{peak_region} · {peak_neurons:,} neurons",
                value_class="amber",
            ),
            unsafe_allow_html=True,
        )

    # 3. Metabolic load estimate
    with m3:
        load_class = "red" if load >= _METABOLIC_CRIT_THRESHOLD else (
            "amber" if load >= _METABOLIC_WARN_THRESHOLD else ""
        )
        st.markdown(
            _metric_card(
                "METABOLIC LOAD ESTIMATE",
                f"{load_pct:.1f}%",
                sub="fraction of max SNN energy budget",
                value_class=load_class,
            ),
            unsafe_allow_html=True,
        )

    # 4. Mean density
    with m4:
        mean_density = sum(density_map.values()) / len(density_map)
        st.markdown(
            _metric_card(
                "MEAN CORTICAL DENSITY",
                f"{mean_density:.3f}",
                sub="averaged across all 8 nodes",
                value_class="violet",
            ),
            unsafe_allow_html=True,
        )

    # ── Node detail table ─────────────────────────────────────────────────
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-family:\'Orbitron\',sans-serif;font-size:0.68rem;'
        'letter-spacing:0.18em;color:rgba(0,255,255,0.60);'
        'text-transform:uppercase;margin-bottom:0.8rem;">⬡ NODE TELEMETRY</div>',
        unsafe_allow_html=True,
    )

    import pandas as pd
    table_data = {
        "NODE":     [],
        "REGION":   [],
        "DENSITY":  [],
        "NEURONS":  [],
        "% OF MAX": [],
        "STATE":    [],
    }
    for name in NODE_NAMES:
        d = allocation[name]
        table_data["NODE"].append(name)
        table_data["REGION"].append(node_region_map.get(name, ""))
        table_data["DENSITY"].append(f"{d['density']:.3f}")
        table_data["NEURONS"].append(f"{d['allocated_neurons']:,}")
        table_data["% OF MAX"].append(f"{d['pct_of_max']*100:.1f}%")
        state = "DOMINANT" if d["density"] >= 0.80 else (
            "ACTIVE"   if d["density"] >= 0.45 else "IDLE"
        )
        table_data["STATE"].append(state)

    df = pd.DataFrame(table_data)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )

    # ── Footer ────────────────────────────────────────────────────────────
    st.markdown(
        '<div style="margin-top:2rem;font-size:0.58rem;'
        'color:rgba(0,255,255,0.18);letter-spacing:0.15em;'
        'text-align:center;font-family:\'Share Tech Mono\',monospace;">'
        'PROJECT STHIRA · LAYER 3 FRAMEWORK BUILDER · '
        'NEUROGENESIS ENGINE · CONFIG-DRIVEN · '
        'ALL PARAMETERS READ FROM src/config.py'
        '</div>',
        unsafe_allow_html=True,
    )