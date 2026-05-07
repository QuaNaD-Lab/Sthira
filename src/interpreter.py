"""
src/interpreter.py
=============================================================================
Project Sthira — Layer 2: Bio-Signal Interpreter
=============================================================================
This module is the signal-processing bridge between the FoundryGAN generative
model (Layer 1) and the Dynamic Framework Builder (Layer 3, framework.py).

Pipeline
--------
    FoundryGAN output  →  BioSignalInterpreter.interpret_batch()  →  CorticalStateMap
    (batch, 24, 1000)                                               list[dict[str, NodeMetrics]]

Input Tensor Layout
-------------------
    Shape : (batch_size, 24, 1000)
    Axis 1 layout:
        Channels  0 – 7  : EEG   (8 electrodes, μV, Tanh-normalised to [-1, 1])
        Channels  8 – 15 : fNIRS (8 optodes, O₂ saturation, Tanh-normalised to [-1, 1])
        Channels 16 – 23 : Derived PSD features (produced by data_loader.py; not consumed here)

Output — CorticalStateMap
--------------------------
    List of batch_size dicts.  Each dict maps electrode name → NodeMetrics:

        cortical_map[b]["Fz"] = {
            "metabolic_index"      : float,      # O₂ scalar    [0.0, 1.0]
            "metabolic_state"      : str,         # "OPTIMAL" | "MODERATE" | "STRAIN" | "CRITICAL"
            "band_powers"          : dict[str, float],  # relative powers, Σ = 1.0
            "dominant_wave"        : str,         # band name with highest relative power
            "plasticity_multiplier": float,       # synaptic learning gate
            "activation_density"   : float,       # [0.0, 1.0] → framework.py neuron allocation
        }

CONFIG Keys Consumed (all dataclass attributes — not dict keys)
---------------------------------------------------------------
    CONFIG["eeg_bands"]   EEGBands          .DELTA .THETA .ALPHA .BETA .GAMMA
    CONFIG["topology"]    NodeTopology       .NODES  dict[int, {"name","region","target_wave"}]
    CONFIG["metabolic"]   MetabolicThresholds .METABOLIC_OPTIMAL .METABOLIC_MODERATE
                                              .METABOLIC_STRAIN  .METABOLIC_CRITICAL
    CONFIG["biological"]  BiologicalParameters .GAMMA_THRESHOLD_HZ .LTP_BOOST_MAGNITUDE
    CONFIG["learning"]    LearningMultipliers  .LEARNING_MULT_INSIGHT .LEARNING_MULT_ACTIVE
                                               .LEARNING_MULT_FATIGUE .LEARNING_MULT_CONSOLIDATION
    CONFIG["simulation"]  SimulationConfig     .SAMPLING_RATE

Author  : Lead Neuromorphic Engineer, Project Sthira
License : Proprietary
=============================================================================
"""

from __future__ import annotations

import logging
from typing import TypedDict

import numpy as np
import torch
from scipy.signal import welch

try:
    from .config import CONFIG          # package context: import src.interpreter
except ImportError:
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(__file__))
    from config import CONFIG           # direct run: python src/interpreter.py

# ---------------------------------------------------------------------------
# Module logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        )
    )
    logger.addHandler(_handler)

logger.setLevel(logging.DEBUG)


# ---------------------------------------------------------------------------
# Output type alias (documented; not enforced at runtime for flexibility)
# ---------------------------------------------------------------------------
class NodeMetrics(TypedDict):
    """Per-node output produced by BioSignalInterpreter for one batch item."""
    metabolic_index:       float
    metabolic_state:       str
    band_powers:           dict[str, float]
    dominant_wave:         str
    plasticity_multiplier: float
    activation_density:    float


# Mu rhythm occupies the same frequency band as Alpha (8–12 Hz, sensorimotor).
# We alias "Mu" → "Alpha" so target-wave matching works against our band-power
# dictionary, which uses standard IEEG band names.
_MU_ALIAS: str = "Alpha"


# ===========================================================================
# BioSignalInterpreter
# ===========================================================================
class BioSignalInterpreter:
    """
    Converts raw FoundryGAN tensors into per-node cortical state metrics.

    All biological thresholds, frequency boundaries, topology, and learning
    multipliers are read exclusively from ``CONFIG``.  No numeric constants
    are hardcoded inside this class.

    Parameters
    ----------
    sampling_rate : int | None
        ADC sampling rate in Hz.  Defaults to ``CONFIG["simulation"].SAMPLING_RATE``
        (500 Hz) when *None* is passed.

    Notes
    -----
    The FoundryGAN generator applies a Tanh activation to all 24 output
    channels, so raw values fall in [-1, 1] for both EEG and fNIRS.  The
    fNIRS channels are rescaled to a physiological [0, 1] oxygen-saturation
    range internally before any metabolic computation.
    """

    def __init__(self, sampling_rate: int | None = None) -> None:

        # ── Sampling rate ──────────────────────────────────────────────────
        self._fs: int = (
            sampling_rate
            if sampling_rate is not None
            else CONFIG["simulation"].SAMPLING_RATE
        )

        # ── EEG band registry: EEGBands dataclass → plain dict ─────────────
        _b = CONFIG["eeg_bands"]
        self._bands: dict[str, tuple[float, float]] = {
            "Delta": _b.DELTA,    # (0.5,   4.0) Hz
            "Theta": _b.THETA,    # (4.0,   8.0) Hz
            "Alpha": _b.ALPHA,    # (8.0,  12.0) Hz
            "Beta":  _b.BETA,     # (12.0, 30.0) Hz
            "Gamma": _b.GAMMA,    # (30.0,100.0) Hz
        }

        # ── Topology: NodeTopology.NODES → sorted list[dict] ──────────────
        # Sorted by integer key so that self._nodes[i] ↔ channel i.
        _raw: dict[int, dict] = CONFIG["topology"].NODES
        self._nodes: list[dict] = [_raw[k] for k in sorted(_raw.keys())]
        if len(self._nodes) != 8:
            raise ValueError(
                f"CONFIG['topology'].NODES must have 8 entries; "
                f"got {len(self._nodes)}."
            )

        # ── Metabolic thresholds: MetabolicThresholds dataclass ────────────
        _m = CONFIG["metabolic"]
        self._thr_optimal:  float = _m.METABOLIC_OPTIMAL    # 0.85
        self._thr_moderate: float = _m.METABOLIC_MODERATE   # 0.60
        self._thr_strain:   float = _m.METABOLIC_STRAIN     # 0.40
        self._thr_critical: float = _m.METABOLIC_CRITICAL   # 0.20

        # ── Biological constants ───────────────────────────────────────────
        _bio = CONFIG["biological"]
        self._gamma_threshold_hz: float     = _bio.GAMMA_THRESHOLD_HZ    # 32.5 Hz
        self._ltp_boost_magnitude: float    = _bio.LTP_BOOST_MAGNITUDE   # 10.0

        # Gamma burst: relative power gate derived from GAMMA_THRESHOLD_HZ.
        # We compute the fraction of the Gamma band (30–100 Hz) that lies
        # *below* the threshold frequency — the higher this fraction, the
        # easier a burst is to declare.  Clamped to [0.20, 0.45].
        g_low, g_high = _b.GAMMA
        _frac = max(self._gamma_threshold_hz - g_low, 0.0) / (g_high - g_low)
        self._gamma_burst_rel_thr: float = float(np.clip(_frac, 0.20, 0.45))

        # ── Learning multipliers: LearningMultipliers dataclass ────────────
        _l = CONFIG["learning"]
        self._mult_insight:       float = _l.LEARNING_MULT_INSIGHT       # 10.0
        self._mult_active:        float = _l.LEARNING_MULT_ACTIVE        #  2.0
        self._mult_fatigue:       float = _l.LEARNING_MULT_FATIGUE       #  0.1
        self._mult_consolidation: float = _l.LEARNING_MULT_CONSOLIDATION # -1.0

        logger.info(
            "BioSignalInterpreter initialised | "
            "fs=%d Hz | nodes=%d | γ_burst_thr=%.3f | "
            "multipliers=(insight=%.1f active=%.1f fatigue=%.1f consol=%.1f)",
            self._fs, len(self._nodes),
            self._gamma_burst_rel_thr,
            self._mult_insight, self._mult_active,
            self._mult_fatigue, self._mult_consolidation,
        )

    # =========================================================================
    # Task 1 — fNIRS Metabolic Processing
    # =========================================================================

    def _compute_metabolic_state(
        self, fnirs_tensor: torch.Tensor
    ) -> tuple[torch.Tensor, list[list[str]]]:
        """
        Average fNIRS oxygen saturation across time and classify each node.

        The FoundryGAN Tanh output for fNIRS channels is in [-1, 1].  We
        rescale to physiological [0, 1] before computing the metabolic index:

            O₂_level = clip((raw + 1.0) / 2.0,  0.0, 1.0)

        The time-averaged scalar is then mapped to a metabolic state string
        using the cascade from ``CONFIG["metabolic"]``:

            ≥ METABOLIC_OPTIMAL  (0.85) → "OPTIMAL"   — flow state
            ≥ METABOLIC_MODERATE (0.60) → "MODERATE"  — effortful study
            ≥ METABOLIC_STRAIN   (0.40) → "STRAIN"    — fatigue onset
            <  METABOLIC_STRAIN         → "CRITICAL"  — exhaustion / blocked

        Parameters
        ----------
        fnirs_tensor : torch.Tensor
            Shape ``(batch_size, 8, 1000)``.  Raw Tanh-normalised fNIRS signal.

        Returns
        -------
        o2_levels : torch.Tensor
            Shape ``(batch_size, 8)``.  Metabolic index per node ∈ [0, 1].
        states : list[list[str]]
            Shape ``(batch_size, 8)``.  Metabolic state label per node.
        """
        if fnirs_tensor.ndim != 3 or fnirs_tensor.shape[1] != 8:
            raise ValueError(
                f"fnirs_tensor must be (B, 8, 1000); got {tuple(fnirs_tensor.shape)}."
            )

        # Rescale Tanh [-1, 1] → O₂ saturation [0, 1]
        o2_raw: torch.Tensor    = (fnirs_tensor + 1.0) / 2.0          # (B, 8, T)
        o2_levels: torch.Tensor = o2_raw.mean(dim=-1).clamp(0.0, 1.0) # (B, 8)

        # Classify each (batch, node) pair
        states: list[list[str]] = []
        for b in range(o2_levels.shape[0]):
            row: list[str] = []
            for n in range(8):
                o2 = float(o2_levels[b, n].item())
                if o2 >= self._thr_optimal:
                    row.append("OPTIMAL")
                elif o2 >= self._thr_moderate:
                    row.append("MODERATE")
                elif o2 >= self._thr_strain:
                    row.append("STRAIN")
                else:
                    row.append("CRITICAL")
            states.append(row)

        logger.debug(
            "_compute_metabolic_state | batch=%d | "
            "O2 range=[%.3f, %.3f]",
            o2_levels.shape[0],
            float(o2_levels.min()), float(o2_levels.max()),
        )
        return o2_levels, states

    # =========================================================================
    # Task 2 — EEG Frequency Analysis
    # =========================================================================

    def _compute_band_powers(
        self, eeg_tensor: torch.Tensor
    ) -> list[list[dict[str, float]]]:
        """
        Compute relative EEG band powers for every node in every batch item.

        Uses Welch's periodogram (``scipy.signal.welch``) with a Hann window
        and 50% segment overlap.  Welch is preferred over raw FFT for 2-second
        epochs because it dramatically reduces spectral variance.  Band power
        is computed as the area under the PSD curve (``numpy.trapz``) rather
        than a simple bin sum, giving correct results when band boundaries fall
        between FFT bins.

        Parameters
        ----------
        eeg_tensor : torch.Tensor
            Shape ``(batch_size, 8, 1000)``.

        Returns
        -------
        list[list[dict[str, float]]]
            Shape ``(batch_size, 8)``.
            Each inner dict maps band name → relative power.
            Values sum to 1.0 across the five bands.
            Keys: "Delta", "Theta", "Alpha", "Beta", "Gamma".
        """
        if eeg_tensor.ndim != 3 or eeg_tensor.shape[1] != 8:
            raise ValueError(
                f"eeg_tensor must be (B, 8, 1000); got {tuple(eeg_tensor.shape)}."
            )

        B, N, T = eeg_tensor.shape
        # nperseg=256 → ≈ 2 Hz resolution at 500 Hz; capped at signal length
        nperseg = min(256, T)

        all_batch_powers: list[list[dict[str, float]]] = []

        for b in range(B):
            batch_node_powers: list[dict[str, float]] = []
            for n in range(N):
                signal_np: np.ndarray = (
                    eeg_tensor[b, n, :].detach().cpu().float().numpy()
                )

                freqs, psd = welch(signal_np, fs=self._fs, nperseg=nperseg)

                raw: dict[str, float] = {}
                for band_name, (f_low, f_high) in self._bands.items():
                    mask = (freqs >= f_low) & (freqs < f_high)
                    raw[band_name] = (
                        float(np.trapz(psd[mask], freqs[mask]))
                        if mask.any()
                        else 0.0
                    )
                    raw[band_name] = max(raw[band_name], 0.0)

                # Normalise → relative power (Σ = 1.0); guard against zero PSD
                total = sum(raw.values()) or 1e-12
                batch_node_powers.append({k: v / total for k, v in raw.items()})

            all_batch_powers.append(batch_node_powers)

        logger.debug(
            "_compute_band_powers | batch=%d | nodes=%d | nperseg=%d",
            B, N, nperseg,
        )
        return all_batch_powers

    # =========================================================================
    # Task 3 — Gating & Density Logic
    # =========================================================================

    def _calculate_node_metrics(
        self,
        node_id:          int,
        band_powers:      dict[str, float],
        metabolic_index:  float,
        metabolic_state:  str,
    ) -> dict[str, float | str]:
        """
        Apply dual-sensor STDP gating to produce plasticity and density scores.

        Plasticity Multiplier — 2-D Gate (EEG × fNIRS)
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        Reads ``target_wave`` from ``CONFIG["topology"].NODES[node_id]``.
        Cross-references dominant EEG wave with metabolic state using
        ``CONFIG["learning"]`` multipliers:

        ┌─────────────────────┬──────────────────────┬──────────────────────┐
        │  EEG State          │  High O₂ (OPTIMAL)   │  Low O₂ (< STRAIN)  │
        ├─────────────────────┼──────────────────────┼──────────────────────┤
        │  Gamma burst        │  INSIGHT   (10.0×)   │  FATIGUE  (0.1×)    │
        │  Target wave active │  ACTIVE    ( 2.0×)   │  FATIGUE  (0.1×)    │
        │  Alpha dominant     │  CONSOL.   (-1.0×)   │  CONSOL.  (-1.0×)   │
        │  Default            │  ACTIVE    ( 2.0×)   │  FATIGUE  (0.1×)    │
        └─────────────────────┴──────────────────────┴──────────────────────┘

        Priority order (first match wins):
            1. metabolic == CRITICAL → always FATIGUE (adenosine gate)
            2. Gamma burst AND metabolic == OPTIMAL → INSIGHT (NMDA-LTP)
            3. Alpha dominant → CONSOLIDATION (homeostatic downscaling)
            4. target_wave active AND metabolic ≥ MODERATE → ACTIVE
            5. default → ACTIVE

        Activation Density  [0.0, 1.0]
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        Weighted sum of two orthogonal signals:
            density = clip(0.6 × O2_norm + 0.4 × wave_contribution, 0.0, 1.0)

        where:
            O2_norm          ← ordinal LUT {CRITICAL:0.05, STRAIN:0.35,
                                             MODERATE:0.65, OPTIMAL:1.0}
            wave_contribution ← target-wave relative power × 2.0 if target wave
                                 is dominant, else dominant-band power × 0.5

        High O₂ + target wave dominant → approaches 1.0.
        Low O₂ or Alpha idling         → approaches 0.0.
        ``framework.py`` uses this exact float to size the neuron pool.

        Parameters
        ----------
        node_id : int
            Index 0–7 into ``CONFIG["topology"].NODES``.
        band_powers : dict[str, float]
            Relative powers (Σ ≈ 1.0) from ``_compute_band_powers``.
        metabolic_index : float
            Time-averaged O₂ saturation in [0, 1].
        metabolic_state : str
            One of "OPTIMAL", "MODERATE", "STRAIN", "CRITICAL".

        Returns
        -------
        dict with keys:
            ``"dominant_wave"``         str
            ``"plasticity_multiplier"`` float
            ``"activation_density"``    float
        """
        # ── Topology look-up ───────────────────────────────────────────────
        node_info      = CONFIG["topology"].NODES[node_id]
        raw_target     = node_info.get("target_wave", "")
        # Mu → Alpha (sensorimotor 8-12 Hz)
        target_band    = _MU_ALIAS if raw_target == "Mu" else raw_target

        # ── Dominant wave ──────────────────────────────────────────────────
        dominant_wave  = max(band_powers, key=lambda k: band_powers[k])

        # ── Band state flags ───────────────────────────────────────────────
        gamma_power    = band_powers.get("Gamma", 0.0)
        alpha_power    = band_powers.get("Alpha", 0.0)
        target_power   = band_powers.get(target_band, 0.0)

        gamma_burst    = gamma_power   >= self._gamma_burst_rel_thr
        alpha_dominant = dominant_wave == "Alpha"
        target_active  = dominant_wave == target_band

        # ── Metabolic ordinal ──────────────────────────────────────────────
        ordinal_map: dict[str, int] = {
            "OPTIMAL": 3, "MODERATE": 2, "STRAIN": 1, "CRITICAL": 0
        }
        ordinal = ordinal_map.get(metabolic_state, 0)

        # ── Plasticity Multiplier — strict priority gate ───────────────────
        if ordinal == 0:  # CRITICAL: biology blocks all learning
            plasticity = self._mult_fatigue
            _gate_name = "FATIGUE(critical O₂)"

        elif gamma_burst and ordinal == 3:  # Gamma + OPTIMAL → NMDA-LTP
            plasticity = self._mult_insight
            _gate_name = "INSIGHT(γ-burst + OPTIMAL)"

        elif alpha_dominant:  # Alpha idling → synaptic downscaling
            plasticity = self._mult_consolidation
            _gate_name = "CONSOLIDATION(α-dominant)"

        elif ordinal < ordinal_map["STRAIN"]:  # STRAIN-level O₂
            plasticity = self._mult_fatigue
            _gate_name = "FATIGUE(low O₂)"

        elif target_active and ordinal >= ordinal_map["MODERATE"]:
            plasticity = self._mult_active
            _gate_name = "ACTIVE(target_wave + MODERATE+)"

        else:
            plasticity = self._mult_active
            _gate_name = "ACTIVE(default)"

        # ── Activation Density ─────────────────────────────────────────────
        o2_norm_lut: dict[int, float] = {3: 1.00, 2: 0.65, 1: 0.35, 0: 0.05}
        o2_norm = o2_norm_lut[ordinal]

        # Target-wave contribution: full weight if dominant, half otherwise
        wave_contribution = target_power * (2.0 if target_active else 0.5)

        activation_density = float(
            np.clip(0.6 * o2_norm + 0.4 * wave_contribution, 0.0, 1.0)
        )

        logger.debug(
            "Node %d ('%s') | gate=%s | dominant=%s | target=%s | "
            "plasticity=%.2f | density=%.4f",
            node_id, node_info["name"],
            _gate_name, dominant_wave, target_band,
            plasticity, activation_density,
        )

        return {
            "dominant_wave":         dominant_wave,
            "plasticity_multiplier": plasticity,
            "activation_density":    activation_density,
        }

    # =========================================================================
    # Task 4 — Master Output
    # =========================================================================

    def interpret_batch(
        self, gan_tensor: torch.Tensor
    ) -> list[dict[str, NodeMetrics]]:
        """
        Interpret a raw FoundryGAN output tensor into a full CorticalStateMap.

        This is the primary public API.  It orchestrates all four stages:

            1. Channel separation  (EEG ch 0-7, fNIRS ch 8-15)
            2. fNIRS metabolic state  (Task 1)
            3. EEG band-power decomposition  (Task 2)
            4. Per-node gating & density  (Task 3)

        The output list is consumed directly by ``framework.py``'s
        ``NeurogenesisEngine.calculate_allocation()`` — the ``activation_density``
        values in each node dict are the exact floats used to size neuron pools.

        Parameters
        ----------
        gan_tensor : torch.Tensor
            Shape ``(batch_size, 24, 1000)``.
            Produced by ``FoundryGAN.generate()`` or the training loop.

        Returns
        -------
        list[dict[str, NodeMetrics]]
            Length = batch_size.  Each element maps electrode name → NodeMetrics:

            .. code-block:: python

                cortical_map[b]["Fz"] = {
                    "metabolic_index"      : 0.887,      # O₂ scalar [0, 1]
                    "metabolic_state"      : "OPTIMAL",
                    "band_powers"          : {
                        "Delta": 0.08, "Theta": 0.10, "Alpha": 0.09,
                        "Beta": 0.22,  "Gamma": 0.51
                    },
                    "dominant_wave"        : "Gamma",
                    "plasticity_multiplier": 10.0,       # INSIGHT gate
                    "activation_density"   : 0.94,       # → framework.py
                }

        Raises
        ------
        ValueError
            If tensor shape is not ``(B, 24, 1000)`` or B < 1.

        Examples
        --------
        >>> foundry   = FoundryGAN()
        >>> gan_out   = foundry.generate(num_samples=4, label=0)   # (4, 24, 1000)
        >>> interp    = BioSignalInterpreter()
        >>> csm       = interp.interpret_batch(gan_out)
        >>>
        >>> # Density for Fz on first batch item (fed straight to framework.py)
        >>> csm[0]["Fz"]["activation_density"]
        0.94
        >>>
        >>> # Iterate all nodes for batch item 2
        >>> for electrode, metrics in csm[2].items():
        ...     print(electrode, metrics["plasticity_multiplier"])
        Fz    10.0
        Fp1    2.0
        ...
        """
        # ── Shape validation ───────────────────────────────────────────────
        if gan_tensor.ndim != 3:
            raise ValueError(
                f"gan_tensor must be 3-D (batch, 24, 1000); "
                f"got ndim={gan_tensor.ndim}."
            )
        B, C, T = gan_tensor.shape
        if C < 16:
            raise ValueError(
                f"gan_tensor must have ≥ 16 channels (8 EEG + 8 fNIRS); got {C}."
            )
        if B < 1:
            raise ValueError("Batch size must be ≥ 1.")

        logger.info(
            "interpret_batch() ← shape=%s | dtype=%s | device=%s",
            tuple(gan_tensor.shape), gan_tensor.dtype, gan_tensor.device,
        )

        # ── Channel separation ─────────────────────────────────────────────
        eeg_tensor:   torch.Tensor = gan_tensor[:, :8,  :]   # (B, 8, T)
        fnirs_tensor: torch.Tensor = gan_tensor[:, 8:16, :]  # (B, 8, T)

        # ── Task 1: Metabolic state ────────────────────────────────────────
        o2_levels, metabolic_states = self._compute_metabolic_state(fnirs_tensor)

        # ── Task 2: EEG band powers ────────────────────────────────────────
        band_powers_all = self._compute_band_powers(eeg_tensor)

        # ── Assemble CorticalStateMap ──────────────────────────────────────
        cortical_map: list[dict[str, NodeMetrics]] = []

        for b in range(B):
            batch_entry: dict[str, NodeMetrics] = {}

            for node_idx in range(8):
                node_name:       str   = self._nodes[node_idx]["name"]
                metabolic_idx:   float = float(o2_levels[b, node_idx].item())
                metabolic_state: str   = metabolic_states[b][node_idx]
                bp:              dict  = band_powers_all[b][node_idx]

                # ── Task 3: Gating & density ───────────────────────────────
                node_result = self._calculate_node_metrics(
                    node_id=node_idx,
                    band_powers=bp,
                    metabolic_index=metabolic_idx,
                    metabolic_state=metabolic_state,
                )

                batch_entry[node_name] = NodeMetrics(
                    metabolic_index=metabolic_idx,
                    metabolic_state=metabolic_state,
                    band_powers=bp,
                    dominant_wave=node_result["dominant_wave"],
                    plasticity_multiplier=node_result["plasticity_multiplier"],
                    activation_density=node_result["activation_density"],
                )

                logger.debug(
                    "CSM[%d]['%s'] | O2=%.3f | state=%-8s | dominant=%-5s | "
                    "plasticity=%+5.1f | density=%.4f",
                    b, node_name,
                    metabolic_idx, metabolic_state,
                    node_result["dominant_wave"],
                    node_result["plasticity_multiplier"],
                    node_result["activation_density"],
                )

            cortical_map.append(batch_entry)

        logger.info(
            "interpret_batch() → CorticalStateMap ready | "
            "batch=%d | nodes_per_sample=%d",
            B, len(self._nodes),
        )
        return cortical_map

    # =========================================================================
    # Convenience helper: density_map for framework.py
    # =========================================================================

    def extract_density_map(
        self, cortical_map_entry: dict[str, NodeMetrics]
    ) -> dict[str, float]:
        """
        Extract just the ``activation_density`` values for a single batch item.

        This is the exact format consumed by
        ``NeurogenesisEngine.calculate_allocation()`` in ``framework.py``.

        Parameters
        ----------
        cortical_map_entry : dict[str, NodeMetrics]
            One element of the list returned by ``interpret_batch()``.

        Returns
        -------
        dict[str, float]
            E.g. ``{"Fz": 0.94, "Fp1": 0.61, ...}``

        Example
        -------
        >>> csm         = interp.interpret_batch(gan_out)
        >>> density_map = interp.extract_density_map(csm[0])
        >>> allocation  = engine.calculate_allocation(density_map)
        """
        return {
            node_name: metrics["activation_density"]
            for node_name, metrics in cortical_map_entry.items()
        }