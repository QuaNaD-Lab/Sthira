"""
src/cortex.py
=============================================================================
Project Sthira — Layer 4: Cortical Instantiator
=============================================================================
This is the terminal layer of the Project Sthira pipeline.  It consumes the
topographical neuron-allocation map produced by the NeurogenesisEngine
(framework.py) and physically instantiates a blank, trainable PyTorch
Spiking Neural Network composed of real SthiraNeuronLayer modules.

Full Pipeline
-------------
    FoundryGAN          →  Layer 1 (models.py)       synthetic bio-signals
    BioSignalInterpreter →  Layer 2 (interpreter.py)  cortical state map
    NeurogenesisEngine  →  Layer 3 (framework.py)    neuron allocation map
    SthiraCortex        →  Layer 4 (cortex.py)        trainable SNN  ← YOU ARE HERE

Outputs
-------
    SthiraCortex  — a valid torch.nn.Module ready for downstream training
    CorticalRenderer — Plotly 3D hyper-dense neuron-cloud visualisation
    Streamlit dashboard — JARVIS-grade live interface

Author  : Lead Cortical Architect, Project Sthira
License : Proprietary
=============================================================================
"""

from __future__ import annotations

import io
import logging
import math
import random
from typing import Any

import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Streamlit-safe CONFIG import (works both as package module and direct run)
# ---------------------------------------------------------------------------
try:
    from .config import CONFIG
    from .neuron import SthiraNeuronLayer
    from .framework import NeurogenesisEngine, NODE_COORDS
except ImportError:
    import sys as _sys
    import os as _os
    _sys.path.insert(0, _os.path.dirname(__file__))
    from config import CONFIG                         # type: ignore
    from neuron import SthiraNeuronLayer              # type: ignore
    from framework import NeurogenesisEngine, NODE_COORDS  # type: ignore

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    ))
    logger.addHandler(_h)
logger.setLevel(logging.DEBUG)

# ---------------------------------------------------------------------------
# Visual constants (matching framework.py palette)
# ---------------------------------------------------------------------------
_BG          = "#000000"
_CYAN        = "#00FFFF"
_VIOLET      = "#BF00FF"
_AMBER       = "#FFB000"
_RED         = "#FF2020"
_GHOST_AXON  = "rgba(0,220,255,0.04)"

# Per-node colour assignment — region semantics drive colour tier
_NODE_COLOURS: dict[str, str] = {
    "Fz":  _CYAN,     # Prefrontal  — executive / insight
    "Fp1": _CYAN,     # Frontal     — working memory
    "C3":  _AMBER,    # Motor L     — efferent / action
    "C4":  _AMBER,    # Motor R     — efferent / action
    "Pz":  _CYAN,     # Parietal    — attention gateway
    "T7":  _VIOLET,   # Temporal    — semantic memory
    "O1":  _VIOLET,   # Occipital L — visual processing
    "O2":  _VIOLET,   # Occipital R — visual processing
}

# Points-per-neuron: render this many scatter points per allocated neuron
# (capped at MAX_RENDER_POINTS total to keep Plotly responsive)
_POINTS_PER_NEURON: float = 0.06
_MAX_RENDER_POINTS: int   = 18_000
_AXON_SAMPLE_PAIRS: int   = 1_800   # number of inter-region axon lines

# Gaussian cloud spread (std-dev in unit-sphere coordinate space)
_CLOUD_SIGMA: float = 0.085


# ===========================================================================
# Task 1 — SthiraCortex: Trainable SNN
# ===========================================================================

class SthiraCortex(nn.Module):
    """
    Dynamically sized Spiking Neural Network instantiated from a neuron-
    allocation map produced by ``NeurogenesisEngine.calculate_allocation()``.

    Architecture
    ------------
    For each of the 8 cortical nodes a ``SthiraNeuronLayer`` is created whose
    ``num_neurons`` equals the ``allocated_neurons`` value from the map.

    The forward pass collects the spike vectors from all 8 nodes, concatenates
    them along the feature axis, and routes them through a dense readout head
    that maps the combined representation to ``output_dim`` logits.

    Parameters
    ----------
    input_dim : int
        Width of the upstream feature vector fed into each cortical node.
    output_dim : int
        Number of output classes / regression targets for the readout layer.
    allocation_map : dict[str, dict]
        Output of ``NeurogenesisEngine.calculate_allocation()``.
        Required key per node: ``"allocated_neurons"`` (int).
    device : str
        ``"cpu"`` or ``"cuda"``.

    Notes
    -----
    The ``SthiraNeuronLayer.forward()`` signature is::

        spikes, v, energy = layer(input_current, metabolic_index, dt)

    We project the raw input ``x`` into each node's current space via a
    learned ``nn.Linear`` projection (``input_dim → allocated_neurons``),
    then pass the result as ``input_current``.  This keeps the spiking
    physics intact while making the whole network end-to-end differentiable
    through the spike events via the spike indicator tensor.
    """

    def __init__(
        self,
        input_dim:      int,
        output_dim:     int,
        allocation_map: dict[str, dict[str, Any]],
        device:         str = "cpu",
    ) -> None:
        super().__init__()

        self.input_dim  = input_dim
        self.output_dim = output_dim
        self.device_str = device

        # Validate allocation_map against topology
        topology_names = [
            CONFIG["topology"].NODES[i]["name"] for i in range(8)
        ]
        for name in topology_names:
            if name not in allocation_map:
                raise ValueError(
                    f"allocation_map missing node '{name}'.  "
                    f"Ensure NeurogenesisEngine.calculate_allocation() was "
                    f"called with all 8 nodes."
                )

        # ── Per-node input projections ─────────────────────────────────────
        # Linear: input_dim → allocated_neurons
        # Converts the upstream feature vector into a per-neuron drive current.
        self.input_projections = nn.ModuleDict({
            name: nn.Linear(
                input_dim,
                allocation_map[name]["allocated_neurons"],
                bias=True,
            )
            for name in topology_names
        })

        # ── Cortical spiking layers ────────────────────────────────────────
        # SthiraNeuronLayer sizes set directly from the allocation map.
        self.cortical_layers = nn.ModuleDict({
            name: SthiraNeuronLayer(
                num_neurons=allocation_map[name]["allocated_neurons"],
                layer_type="excitatory",
                device=device,
            )
            for name in topology_names
        })

        # ── Associative integration layer ──────────────────────────────────
        # Concatenated spike vectors from all 8 nodes → shared representation
        total_hidden = sum(
            allocation_map[name]["allocated_neurons"]
            for name in topology_names
        )
        self.integration = nn.Sequential(
            nn.Linear(total_hidden, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(p=0.15),
        )

        # ── Readout head ───────────────────────────────────────────────────
        self.readout = nn.Linear(512, output_dim)

        # Store allocation metadata for introspection
        self.allocation_map  = allocation_map
        self.topology_names  = topology_names
        self.total_neurons   = total_hidden

        logger.info(
            "SthiraCortex instantiated | nodes=%d | total_neurons=%d | "
            "input_dim=%d | output_dim=%d | trainable_params=%d",
            len(topology_names),
            total_hidden,
            input_dim,
            output_dim,
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

    # ------------------------------------------------------------------
    def reset_all_nodes(self, batch_size: int = 1) -> None:
        """Reset membrane potentials and ATP reserves across all nodes."""
        for layer in self.cortical_layers.values():
            layer.reset_state(batch_size)

    # ------------------------------------------------------------------
    def forward(
        self,
        x:               torch.Tensor,
        metabolic_index:  torch.Tensor,
        dt:              float = 0.1,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Single forward step through the full cortical hierarchy.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(batch_size, input_dim)``.  Upstream sensory feature vector.
        metabolic_index : torch.Tensor
            Shape ``(batch_size, 8)``.  Per-node O₂ saturation in [0, 1].
            Sourced from ``BioSignalInterpreter._compute_metabolic_state()``.
            Passed directly to each ``SthiraNeuronLayer`` so that ATP gating
            operates on accurate per-region metabolic data.
        dt : float
            Integration timestep in milliseconds (default 0.1 ms).

        Returns
        -------
        logits : torch.Tensor
            Shape ``(batch_size, output_dim)``.  Raw pre-softmax scores.
        node_states : dict[str, torch.Tensor]
            Spike vectors per node — ``{node_name: spikes (B, N)}`` — for
            downstream analysis and visualisation.
        """
        batch_size = x.shape[0]
        spike_vectors: list[torch.Tensor] = []
        node_states:   dict[str, torch.Tensor] = {}

        for node_idx, node_name in enumerate(self.topology_names):
            # Project input to neuron-count-sized drive current
            drive: torch.Tensor = self.input_projections[node_name](x)  # (B, N_i)

            # Extract per-node metabolic index: shape (B, 1) → broadcast to (B, N_i)
            met_scalar = metabolic_index[:, node_idx].unsqueeze(-1)       # (B, 1)
            met_expand = met_scalar.expand_as(drive)                       # (B, N_i)

            # Spiking dynamics with metabolic ATP gate
            spikes, _v, _energy = self.cortical_layers[node_name](
                input_current=drive,
                metabolic_index=met_expand,
                dt=dt,
            )

            spike_float = spikes.float()   # (B, N_i)  boolean → float
            spike_vectors.append(spike_float)
            node_states[node_name] = spike_float

        # Concatenate all node outputs → (B, total_neurons)
        combined = torch.cat(spike_vectors, dim=-1)

        # Associative integration + readout
        integrated = self.integration(combined)   # (B, 512)
        logits     = self.readout(integrated)      # (B, output_dim)

        return logits, node_states

    # ------------------------------------------------------------------
    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ------------------------------------------------------------------
    def metabolic_capacity(self) -> float:
        """
        Return the fraction of the theoretical maximum network size that
        this instantiation occupies.  Mirrors ``NeurogenesisEngine.metabolic_load()``.
        """
        max_per_node  = int(1_250 * (1.0 + 5.0))   # base × (1 + scale)
        max_total     = max_per_node * 8
        return self.total_neurons / max_total

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        """Pretty-print summary line inside print(cortex)."""
        return (
            f"total_neurons={self.total_neurons:,}, "
            f"input_dim={self.input_dim}, "
            f"output_dim={self.output_dim}, "
            f"trainable_params={self.trainable_parameters():,}"
        )


# ===========================================================================
# Task 2 — CorticalRenderer: Hyper-Dense 3D Point-Cloud
# ===========================================================================

class CorticalRenderer:
    """
    Renders the instantiated SthiraCortex as a hyper-dense 3D Plotly figure.

    For each cortical node, a 3D Gaussian point-cloud is generated centred
    on the node's 10-20 system coordinates.  The number of rendered points
    scales with ``allocated_neurons`` so visually denser regions dominate.
    Random inter-regional axon lines are drawn between individual point-cloud
    members to mimic white-matter connectivity.

    Parameters
    ----------
    allocation_map : dict[str, dict]
        From ``NeurogenesisEngine.calculate_allocation()``.
    seed : int
        Random seed for reproducible clouds.
    """

    def __init__(
        self,
        allocation_map: dict[str, dict[str, Any]],
        seed:           int = 42,
    ) -> None:
        self.allocation_map = allocation_map
        self.rng            = np.random.default_rng(seed)

        # Total requested render points
        total_neurons = sum(
            v["allocated_neurons"] for v in allocation_map.values()
        )
        raw_total = int(total_neurons * _POINTS_PER_NEURON)
        self._scale_factor = min(1.0, _MAX_RENDER_POINTS / max(raw_total, 1))

        logger.info(
            "CorticalRenderer initialised | total_neurons=%d | "
            "render_scale=%.3f | max_points=%d",
            total_neurons, self._scale_factor, _MAX_RENDER_POINTS,
        )

    # ------------------------------------------------------------------
    def _gaussian_cloud(
        self,
        centre:    tuple[float, float, float],
        n_neurons: int,
        sigma:     float = _CLOUD_SIGMA,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate a Gaussian point-cloud around a 3D centre coordinate.

        The number of rendered points is scaled by ``_POINTS_PER_NEURON``
        and the global scale factor to respect the ``_MAX_RENDER_POINTS`` cap.
        """
        n_points = max(30, int(n_neurons * _POINTS_PER_NEURON * self._scale_factor))
        cx, cy, cz = centre
        x = self.rng.normal(cx, sigma,     n_points)
        y = self.rng.normal(cy, sigma,     n_points)
        z = self.rng.normal(cz, sigma * 0.8, n_points)   # slightly flatter vertically
        return x, y, z

    # ------------------------------------------------------------------
    def build_figure(self) -> go.Figure:
        """
        Construct the full holographic 3D cortex figure.

        Returns
        -------
        go.Figure
            Plotly figure with:
            - Per-node Gaussian neuron point-clouds
            - Glowing anchor orbs at electrode positions
            - Random inter-regional axon traces
            - Pitch-black background with neon palette
        """
        fig = go.Figure()

        # ── Step 1: generate all clouds and collect points ─────────────────
        cloud_data: dict[str, dict] = {}

        for node_name, alloc in self.allocation_map.items():
            if node_name not in NODE_COORDS:
                continue

            centre    = NODE_COORDS[node_name]
            n_neurons = alloc["allocated_neurons"]
            colour    = _NODE_COLOURS.get(node_name, _CYAN)

            x, y, z = self._gaussian_cloud(centre, n_neurons)
            cloud_data[node_name] = {
                "x": x, "y": y, "z": z,
                "colour": colour,
                "n_neurons": n_neurons,
                "centre": centre,
            }

        # ── Step 2: axon / white-matter traces ─────────────────────────────
        # Sample random point pairs between DIFFERENT regions
        node_names = list(cloud_data.keys())
        axon_xs: list[float | None] = []
        axon_ys: list[float | None] = []
        axon_zs: list[float | None] = []

        pairs_added = 0
        attempts    = 0
        max_attempts = _AXON_SAMPLE_PAIRS * 6

        while pairs_added < _AXON_SAMPLE_PAIRS and attempts < max_attempts:
            attempts += 1
            na, nb = self.rng.choice(node_names, size=2, replace=False)
            cd_a, cd_b = cloud_data[na], cloud_data[nb]
            if len(cd_a["x"]) == 0 or len(cd_b["x"]) == 0:
                continue

            ia = int(self.rng.integers(0, len(cd_a["x"])))
            ib = int(self.rng.integers(0, len(cd_b["x"])))

            axon_xs += [cd_a["x"][ia], cd_b["x"][ib], None]
            axon_ys += [cd_a["y"][ia], cd_b["y"][ib], None]
            axon_zs += [cd_a["z"][ia], cd_b["z"][ib], None]
            pairs_added += 1

        # Draw all axons in a single trace for performance
        fig.add_trace(go.Scatter3d(
            x=axon_xs, y=axon_ys, z=axon_zs,
            mode="lines",
            line=dict(color=_GHOST_AXON, width=1),
            hoverinfo="skip",
            showlegend=False,
            name="axons",
        ))

        # ── Step 3: neuron point-clouds ────────────────────────────────────
        for node_name, cd in cloud_data.items():
            n_pts    = len(cd["x"])
            colour   = cd["colour"]
            density  = self.allocation_map[node_name]["density"]
            n_neurons = cd["n_neurons"]

            # Point opacity and size vary with density — denser = brighter
            base_opacity = 0.25 + 0.50 * density
            point_size   = 1.2 + 1.8 * density

            # Outer halo layer — very faint, large
            fig.add_trace(go.Scatter3d(
                x=cd["x"], y=cd["y"], z=cd["z"],
                mode="markers",
                marker=dict(
                    size=point_size * 3.5,
                    color=colour,
                    opacity=base_opacity * 0.06,
                    line=dict(width=0),
                ),
                hoverinfo="skip",
                showlegend=False,
                name=f"{node_name}_halo",
            ))

            # Core neuron points
            hover = [
                f"<b>{node_name}</b><br>"
                f"Neurons: {n_neurons:,}<br>"
                f"Density: {density:.3f}<br>"
                f"Region: {CONFIG['topology'].NODES[list(NODE_COORDS.keys()).index(node_name)]['region']}"
            ] * n_pts

            fig.add_trace(go.Scatter3d(
                x=cd["x"], y=cd["y"], z=cd["z"],
                mode="markers",
                marker=dict(
                    size=point_size,
                    color=colour,
                    opacity=base_opacity,
                    line=dict(width=0),
                ),
                hovertext=hover,
                hoverinfo="text",
                showlegend=True,
                name=f"{node_name} ({n_neurons:,}n)",
            ))

        # ── Step 4: anchor orbs at exact electrode positions ───────────────
        orb_names  = list(cloud_data.keys())
        orb_x      = [NODE_COORDS[n][0] for n in orb_names]
        orb_y      = [NODE_COORDS[n][1] for n in orb_names]
        orb_z      = [NODE_COORDS[n][2] for n in orb_names]
        orb_cols   = [_NODE_COLOURS.get(n, _CYAN) for n in orb_names]
        orb_sizes  = [
            14 + 28 * self.allocation_map[n]["pct_of_max"]
            for n in orb_names
        ]

        # Glow ring
        fig.add_trace(go.Scatter3d(
            x=orb_x, y=orb_y, z=orb_z,
            mode="markers",
            marker=dict(size=[s * 2.8 for s in orb_sizes],
                        color=orb_cols, opacity=0.07,
                        line=dict(width=0)),
            hoverinfo="skip", showlegend=False, name="orb_glow",
        ))

        # Solid core
        orb_hover = [
            f"<b>{n}</b>  {self.allocation_map[n]['allocated_neurons']:,} neurons"
            for n in orb_names
        ]
        fig.add_trace(go.Scatter3d(
            x=orb_x, y=orb_y, z=orb_z,
            mode="markers+text",
            marker=dict(size=orb_sizes, color=orb_cols, opacity=0.95,
                        line=dict(color="white", width=1)),
            text=orb_names,
            textposition="top center",
            textfont=dict(size=11, color="white", family="monospace"),
            hovertext=orb_hover, hoverinfo="text",
            showlegend=False, name="electrodes",
        ))

        # ── Layout ─────────────────────────────────────────────────────────
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor=_BG,
            height=720,
            margin=dict(l=0, r=0, t=0, b=0),
            scene=dict(
                bgcolor=_BG,
                xaxis=dict(visible=False, range=[-1.4, 1.4]),
                yaxis=dict(visible=False, range=[-1.4, 1.4]),
                zaxis=dict(visible=False, range=[-0.7, 1.4]),
                aspectmode="manual",
                aspectratio=dict(x=1, y=1.1, z=1.1),
                camera=dict(
                    eye=dict(x=1.55, y=-1.20, z=0.85),
                    up=dict(x=0, y=0, z=1),
                ),
            ),
            legend=dict(
                x=0.01, y=0.98,
                bgcolor="rgba(0,0,0,0.6)",
                bordercolor="rgba(0,255,255,0.2)",
                borderwidth=1,
                font=dict(color="white", size=10, family="monospace"),
            ),
            hoverlabel=dict(
                bgcolor="#060614",
                bordercolor=_CYAN,
                font=dict(color="white", size=11, family="monospace"),
            ),
        )
        return fig


# ===========================================================================
# Task 3 — Streamlit Dashboard
# ===========================================================================

def _page_css() -> str:
    return """
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@300;400;700;900&family=Courier+Prime:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Courier Prime', monospace;
    background-color: #000000 !important;
    color: #B0C4CC;
}

/* ── Scanline overlay ─────────────────────────────────────── */
body::after {
    content:'';
    position:fixed; inset:0;
    background: repeating-linear-gradient(
        0deg,
        rgba(0,0,0,0.03) 0px,
        rgba(0,0,0,0.03) 1px,
        transparent 1px,
        transparent 3px
    );
    pointer-events:none; z-index:9999;
}

/* ── Master header ────────────────────────────────────────── */
.cortex-title {
    font-family: 'Exo 2', sans-serif;
    font-weight: 900;
    font-size: 2.0rem;
    letter-spacing: 0.16em;
    color: #00FFFF;
    text-shadow:
        0 0 6px  #00FFFF,
        0 0 20px rgba(0,255,255,0.4),
        0 0 60px rgba(0,255,255,0.12);
    text-transform: uppercase;
    line-height: 1.1;
}
.cortex-sub {
    font-family: 'Courier Prime', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.24em;
    color: rgba(0,255,255,0.38);
    text-transform: uppercase;
    margin-top: 0.2rem;
    margin-bottom: 1.6rem;
}

/* ── Section labels ───────────────────────────────────────── */
.section-label {
    font-family: 'Exo 2', sans-serif;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.28em;
    color: rgba(0,255,255,0.45);
    text-transform: uppercase;
    border-bottom: 1px solid rgba(0,255,255,0.10);
    padding-bottom: 4px;
    margin-bottom: 0.8rem;
    margin-top: 1.4rem;
}

/* ── Metric cards ─────────────────────────────────────────── */
.m-card {
    background: #03030f;
    border: 1px solid rgba(0,255,255,0.14);
    border-top: 2px solid;
    border-radius: 3px;
    padding: 1.1rem 1.3rem 1.0rem;
    position: relative;
}
.m-card.cyan  { border-top-color: #00FFFF; }
.m-card.amber { border-top-color: #FFB000; }
.m-card.violet{ border-top-color: #BF00FF; }
.m-card.red   { border-top-color: #FF2020; }

.m-label {
    font-size: 0.58rem;
    letter-spacing: 0.22em;
    color: rgba(180,200,210,0.45);
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.m-value {
    font-family: 'Exo 2', monospace;
    font-weight: 700;
    font-size: 1.9rem;
    line-height: 1.0;
}
.m-value.cyan   { color:#00FFFF; text-shadow:0 0 10px rgba(0,255,255,0.45); }
.m-value.amber  { color:#FFB000; text-shadow:0 0 10px rgba(255,176,0,0.45); }
.m-value.violet { color:#BF00FF; text-shadow:0 0 10px rgba(191,0,255,0.45); }
.m-value.red    { color:#FF2020; text-shadow:0 0 10px rgba(255,32,32,0.45); }
.m-sub {
    font-size: 0.60rem;
    color: rgba(160,180,190,0.35);
    margin-top: 0.25rem;
}

/* ── Code block override ──────────────────────────────────── */
[data-testid="stCode"] {
    background: #020210 !important;
    border: 1px solid rgba(0,255,255,0.10) !important;
    border-radius: 3px !important;
}
[data-testid="stCode"] code {
    font-family: 'Courier Prime', monospace !important;
    font-size: 0.72rem !important;
    color: #7FDBFF !important;
}

/* ── Sidebar ──────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #020210 !important;
    border-right: 1px solid rgba(0,255,255,0.08) !important;
}
[data-testid="stSidebar"] label {
    font-family: 'Courier Prime', monospace !important;
    font-size: 0.70rem !important;
    letter-spacing: 0.10em;
    color: rgba(0,255,255,0.65) !important;
    text-transform: uppercase;
}
[data-testid="stSlider"] [role="slider"] { background-color: #00FFFF !important; }

/* ── Divider ──────────────────────────────────────────────── */
.div-line {
    border: none;
    border-top: 1px solid rgba(0,255,255,0.08);
    margin: 1.2rem 0;
}

/* ── Status pill ──────────────────────────────────────────── */
.pill {
    display:inline-block;
    padding: 2px 10px;
    border-radius: 2px;
    font-size: 0.58rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    font-family: 'Courier Prime', monospace;
}
.pill-ok   { background:rgba(0,255,100,0.10); color:#00FF64;
             border:1px solid rgba(0,255,100,0.25); }
.pill-warn { background:rgba(255,176,0,0.10);  color:#FFB000;
             border:1px solid rgba(255,176,0,0.25); }
.pill-crit { background:rgba(255,32,32,0.10);  color:#FF2020;
             border:1px solid rgba(255,32,32,0.25); }
</style>
"""


def _card(label: str, value: str, sub: str, colour: str) -> str:
    return (
        f'<div class="m-card {colour}">'
        f'<div class="m-label">{label}</div>'
        f'<div class="m-value {colour}">{value}</div>'
        f'<div class="m-sub">{sub}</div>'
        f'</div>'
    )


def _section(title: str) -> str:
    return f'<div class="section-label">⬡ {title}</div>'


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import streamlit as st

    st.set_page_config(
        page_title="STHIRA // CORTICAL INSTANTIATOR",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_page_css(), unsafe_allow_html=True)

    # ── Sidebar: density controls ─────────────────────────────────────────
    NODE_NAMES = ["Fz", "Fp1", "C3", "C4", "Pz", "T7", "O1", "O2"]
    REGIONS    = {
        CONFIG["topology"].NODES[i]["name"]:
        CONFIG["topology"].NODES[i]["region"]
        for i in range(8)
    }

    with st.sidebar:
        st.markdown(
            '<div style="font-family:\'Exo 2\',sans-serif;font-weight:700;'
            'font-size:0.78rem;letter-spacing:0.20em;color:#00FFFF;'
            'text-transform:uppercase;border-bottom:1px solid rgba(0,255,255,0.18);'
            'padding-bottom:6px;margin-bottom:14px;">⬡ DENSITY CONTROL</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="font-size:0.60rem;color:rgba(0,255,255,0.38);'
            'letter-spacing:0.12em;margin-bottom:14px;">'
            'SIMULATES INTERPRETER OUTPUT<br>activation_density ∈ [0.0, 1.0]'
            '</div>', unsafe_allow_html=True,
        )

        defaults = {"Fz": 0.90, "Fp1": 0.55, "C3": 0.40, "C4": 0.45,
                    "Pz": 0.70, "T7": 0.35, "O1": 0.20, "O2": 0.22}

        density_map: dict[str, float] = {
            name: st.slider(
                f"{name}  ·  {REGIONS[name]}",
                0.00, 1.00, defaults[name], 0.01, key=f"d_{name}"
            )
            for name in NODE_NAMES
        }

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.58rem;color:rgba(0,255,255,0.28);'
            'letter-spacing:0.10em;">'
            'COLOUR KEY<br>'
            '<span style="color:#FFB000;">■</span> DOMINANT  (≥ 0.80)<br>'
            '<span style="color:#00FFFF;">■</span> ACTIVE    (≥ 0.45)<br>'
            '<span style="color:#BF00FF;">■</span> IDLE      (< 0.45)'
            '</div>', unsafe_allow_html=True,
        )

    # ── Compute allocation ────────────────────────────────────────────────
    engine        = NeurogenesisEngine()
    allocation    = engine.calculate_allocation(density_map)

    # ── Instantiate SthiraCortex ──────────────────────────────────────────
    INPUT_DIM  = 128
    OUTPUT_DIM = 10
    cortex = SthiraCortex(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        allocation_map=allocation,
    )

    # ── Derived metrics ───────────────────────────────────────────────────
    total_neurons   = cortex.total_neurons
    trainable_params = cortex.trainable_parameters()
    met_cap         = cortex.metabolic_capacity()
    peak_node       = engine.peak_node(allocation)
    peak_neurons    = allocation[peak_node]["allocated_neurons"]

    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="cortex-title">STHIRA CORTICAL INSTANTIATOR</div>'
        '<div class="cortex-sub">'
        'LAYER 4 · SPIKING NEURAL NETWORK · DYNAMIC ARCHITECTURE · '
        'METABOLIC-GATED STDP · PROJECT STHIRA</div>',
        unsafe_allow_html=True,
    )

    # ── Metric row ────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4, gap="medium")

    with c1:
        st.markdown(
            _card("TOTAL INSTANTIATED NEURONS", f"{total_neurons:,}",
                  f"across {len(NODE_NAMES)} cortical nodes", "cyan"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            _card("TRAINABLE PARAMETERS", f"{trainable_params:,}",
                  f"input_dim={INPUT_DIM} → output_dim={OUTPUT_DIM}", "violet"),
            unsafe_allow_html=True,
        )
    with c3:
        cap_pct   = met_cap * 100
        cap_col   = "red" if met_cap > 0.9 else ("amber" if met_cap > 0.7 else "cyan")
        cap_label = "CRITICAL" if met_cap > 0.9 else ("HIGH" if met_cap > 0.7 else "NOMINAL")
        st.markdown(
            _card("CURRENT METABOLIC CAP", f"{cap_pct:.1f}%",
                  f"SNN energy budget utilisation · {cap_label}", cap_col),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            _card("PEAK ACTIVITY NODE", peak_node,
                  f"{REGIONS[peak_node]} · {peak_neurons:,} neurons", "amber"),
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="div-line">', unsafe_allow_html=True)

    # ── 3D Cortex visualisation ───────────────────────────────────────────
    st.markdown(_section("HYPER-DENSE CORTICAL ARCHITECTURE"), unsafe_allow_html=True)

    renderer = CorticalRenderer(allocation_map=allocation)
    fig      = renderer.build_figure()
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown('<hr class="div-line">', unsafe_allow_html=True)

    # ── PyTorch architecture printout ─────────────────────────────────────
    col_arch, col_nodes = st.columns([3, 2], gap="large")

    with col_arch:
        st.markdown(
            _section("PYTORCH NETWORK ARCHITECTURE"), unsafe_allow_html=True
        )

        # Capture print(cortex) output
        buf = io.StringIO()
        buf.write(str(cortex))
        arch_str = buf.getvalue()

        st.code(arch_str, language="text")

        # Status badge
        if met_cap > 0.9:
            badge = '<span class="pill pill-crit">⚠ CRITICAL LOAD</span>'
        elif met_cap > 0.7:
            badge = '<span class="pill pill-warn">⚡ HIGH LOAD</span>'
        else:
            badge = '<span class="pill pill-ok">◉ NETWORK NOMINAL</span>'
        st.markdown(badge, unsafe_allow_html=True)

    with col_nodes:
        st.markdown(_section("NODE ALLOCATION TELEMETRY"), unsafe_allow_html=True)

        import pandas as pd

        rows = []
        for name in NODE_NAMES:
            d = allocation[name]
            state = (
                "DOMINANT" if d["density"] >= 0.80 else
                "ACTIVE"   if d["density"] >= 0.45 else
                "IDLE"
            )
            rows.append({
                "NODE":    name,
                "REGION":  REGIONS[name],
                "DENSITY": f"{d['density']:.3f}",
                "NEURONS": f"{d['allocated_neurons']:,}",
                "% MAX":   f"{d['pct_of_max']*100:.1f}%",
                "STATE":   state,
            })

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )

    # ── Footer ────────────────────────────────────────────────────────────
    st.markdown(
        '<div style="margin-top:2.5rem;text-align:center;font-size:0.56rem;'
        'color:rgba(0,255,255,0.15);letter-spacing:0.18em;'
        'font-family:\'Courier Prime\',monospace;">'
        'PROJECT STHIRA · LAYER 4 CORTICAL INSTANTIATOR · '
        'SthiraCortex(input_dim=128, output_dim=10) · '
        'ALL PARAMETERS FROM src/config.py'
        '</div>',
        unsafe_allow_html=True,
    )
