"""
src/config.py
=============================================================================
Project Sthira - Cognitive DNA Configuration
=============================================================================
This module defines the complete parameter space for the Bio-Mimetic Digital
Twin. Every constant here represents a biological constraint or cognitive
mechanism extracted from neuroscience literature and empirical calibration.

Architecture Philosophy:
- EEG (Electrical Activity) = WHAT type of learning occurs
- fNIRS (Metabolic Activity) = WHETHER learning can occur
- SNN (Spiking Network) = WHERE learning is encoded

Import Safety
-------------
This file is imported both as a package module (``from .config import CONFIG``)
and directly by Streamlit (``streamlit run src/framework.py``).  All other
modules in ``src/`` use the following pattern to handle both cases:

    try:
        from .config import CONFIG          # package context (normal)
    except ImportError:
        import sys, os
        sys.path.insert(0, os.path.dirname(__file__))
        from config import CONFIG           # direct Streamlit run

Author: Lead Neuromorphic Engineer, Project Sthira
License: Proprietary
=============================================================================
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


# =============================================================================
# SYSTEM PATHS
# =============================================================================

@dataclass(frozen=True)
class SystemPaths:
    """
    Filesystem structure for data persistence and model checkpoints.

    Biological Analogy:
        - DATA_DIR:       Sensory input buffer (raw experience)
        - LOG_DIR:        Episodic memory trace (system history)
        - CHECKPOINT_DIR: Long-term potentiation storage (learned weights)
        - GAN_MODEL_PATH: Generative model for synthetic EEG (data augmentation)
    """
    DATA_DIR:        str = "data/"
    LOG_DIR:         str = "logs/"
    CHECKPOINT_DIR:  str = "checkpoints/"
    GAN_MODEL_PATH:  str = "checkpoints/foundry_gan.pth"


# =============================================================================
# EEG FREQUENCY BANDS (Hz)
# =============================================================================

@dataclass(frozen=True)
class EEGBands:
    """
    Standard frequency decomposition of human brainwaves (10-20 system).

    Biological Significance:
        - DELTA (0.5–4 Hz):   Deep sleep, unconscious processing
        - THETA (4–8 Hz):     Memory consolidation, creativity, REM sleep
        - ALPHA (8–12 Hz):    Relaxed awareness, inhibitory control
        - BETA  (12–30 Hz):   Active thinking, focused attention
        - GAMMA (30–100 Hz):  Insight, binding problem, conscious perception

    Band boundaries are contiguous (DELTA[1] == THETA[0], etc.) so that
    relative-power calculations via numpy.trapz cover the full spectrum
    without gaps or overlaps.

    Source: Niedermeyer's Electroencephalography (6th Ed.)
    """
    DELTA: Tuple[float, float] = (0.5,   4.0)
    THETA: Tuple[float, float] = (4.0,   8.0)
    ALPHA: Tuple[float, float] = (8.0,  12.0)
    BETA:  Tuple[float, float] = (12.0, 30.0)
    GAMMA: Tuple[float, float] = (30.0, 100.0)


# =============================================================================
# 8-NODE TOPOLOGY (10-20 SYSTEM MAPPING)
# =============================================================================

@dataclass(frozen=True)
class NodeTopology:
    """
    Spatial mapping of electrodes to cortical regions and target oscillations.

    Architecture: 8 nodes distributed across cognitive control regions.

    Node Mapping:
        Index | Electrode | Cortical Region        | Target Wave | Function
        ------|-----------|------------------------|-------------|------------------
        0     | Fz        | Prefrontal Cortex      | Gamma       | Executive control
        1     | Fp1       | Frontal Pole (L)       | Beta        | Working memory
        2     | C3        | Motor Cortex (L)       | Mu          | Motor planning
        3     | C4        | Motor Cortex (R)       | Mu          | Motor execution
        4     | Pz        | Parietal Lobe          | Alpha       | Attention gateway
        5     | T7        | Temporal Lobe (L)      | Theta       | Semantic memory
        6     | O1        | Occipital Lobe (L)     | Alpha       | Visual processing
        7     | O2        | Occipital Lobe (R)     | Alpha       | Visual processing

    Note:
        Mu rhythm (8–12 Hz) occupies the same frequency range as Alpha and is
        treated as an Alpha-band alias in interpreter.py for band-power matching.

    Source: International 10-20 System (Jasper, 1958)
    """
    NODES: Dict[int, Dict[str, str]] = field(default_factory=lambda: {
        0: {"name": "Fz",  "region": "Prefrontal",     "target_wave": "Gamma"},
        1: {"name": "Fp1", "region": "Frontal",         "target_wave": "Beta"},
        2: {"name": "C3",  "region": "Motor_Left",      "target_wave": "Mu"},
        3: {"name": "C4",  "region": "Motor_Right",     "target_wave": "Mu"},
        4: {"name": "Pz",  "region": "Parietal",        "target_wave": "Alpha"},
        5: {"name": "T7",  "region": "Temporal",        "target_wave": "Theta"},
        6: {"name": "O1",  "region": "Occipital_Left",  "target_wave": "Alpha"},
        7: {"name": "O2",  "region": "Occipital_Right", "target_wave": "Alpha"},
    })


# =============================================================================
# BIOLOGICAL PARAMETERS (COGNITIVE DNA)
# =============================================================================

@dataclass(frozen=True)
class BiologicalParameters:
    """
    Core plasticity constants governing synaptic dynamics.

    Calibration Source: Project Sthira Architecture Documentation

    Parameters:
        BASE_LEARNING_RATE (0.025):
            Baseline synaptic plasticity coefficient.
            Represents spontaneous AMPA receptor insertion rate.
            Tuned to prevent catastrophic forgetting in continual learning.

        SYNAPTIC_DECAY_RATE (0.002):
            Natural forgetting rate (homeostatic plasticity).
            Prevents runaway potentiation (synaptic scaling).
            Models protein degradation and receptor internalization.

        INHIBITORY_STRENGTH (0.35):
            GABAergic influence on pyramidal neurons.
            Maintains excitatory/inhibitory (E/I) balance.
            Critical for preventing epileptiform activity in simulation.

        GAMMA_THRESHOLD_HZ (32.5):
            Minimum frequency to trigger "Insight" learning mode.
            Based on 40 Hz gamma binding hypothesis (Singer, 1999).
            Slightly lowered to account for individual variability.
            Used by interpreter.py to derive a relative-power burst threshold.

        LTP_BOOST_MAGNITUDE (10.0):
            Multiplier for Long-Term Potentiation during Gamma bursts.
            Models NMDA receptor-mediated Ca²⁺ influx.
            Represents "Eureka moment" synaptic amplification.
            Mirrors LEARNING_MULT_INSIGHT in LearningMultipliers.

        BASELINE_METABOLIC_INDEX (0.82):
            Nominal oxygen saturation in healthy resting state.
            Derived from fNIRS normative data (Scholkmann et al., 2014).
            Reference point for metabolic gating.
    """
    BASE_LEARNING_RATE:       float = 0.025
    SYNAPTIC_DECAY_RATE:      float = 0.002
    INHIBITORY_STRENGTH:      float = 0.35
    GAMMA_THRESHOLD_HZ:       float = 32.5
    LTP_BOOST_MAGNITUDE:      float = 10.0
    BASELINE_METABOLIC_INDEX: float = 0.82


# =============================================================================
# METABOLIC THRESHOLDS (fNIRS — OXYGEN GATING)
# =============================================================================

@dataclass(frozen=True)
class MetabolicThresholds:
    """
    fNIRS-derived oxygen saturation levels that gate learning capacity.

    The Metabolic Hierarchy (Oxygen as Neuromodulator):

        OPTIMAL  (0.85): "Flow State"
            Peak cognitive performance; full learning capacity enabled.
            Observed during expert skill execution.
            Allows maximum synaptic modification.

        MODERATE (0.60): "Effortful Study"
            Deliberate practice regime; reduced but functional learning.
            Typical during novel task acquisition.

        STRAIN   (0.40): "Fatigue Onset"
            Declining performance zone; severely limited plasticity.
            Triggers compensatory mechanisms; risk of encoding errors.

        CRITICAL (0.20): "Exhaustion / Forced Sleep"
            Cognitive failure threshold; learning fully blocked.
            Models adenosine-mediated sleep pressure.

    Biological Basis:
        - Neurons consume ~20 % of body's oxygen despite 2 % body mass.
        - Learning requires ATP for vesicle recycling and protein synthesis.
        - Low O₂ triggers HIF-1α pathway, prioritising survival over plasticity.

    Source: Project Sthira Documentation Page 1
    """
    METABOLIC_OPTIMAL:  float = 0.85   # Flow state
    METABOLIC_MODERATE: float = 0.60   # Effortful study
    METABOLIC_STRAIN:   float = 0.40   # Fatigue onset
    METABOLIC_CRITICAL: float = 0.20   # Exhaustion / forced sleep


# =============================================================================
# IZHIKEVICH NEURON CONSTANTS (SthiraNeuronV2)
# =============================================================================

@dataclass(frozen=True)
class IzhikevichNeuronParams:
    """
    Biophysical constants for the Izhikevich spiking neuron model.

    The Izhikevich model balances biological realism with computational
    efficiency, reproducing 20+ cortical neuron firing patterns with just
    2 state variables (v, u).

    Parameters:
        V_REST (-65.0 mV):
            Resting membrane potential.  Equilibrium when no input present.
            Matches experimental data from cortical pyramidal cells.

        U_RESET (-13.0):
            Recovery variable reset value after a spike.
            Controls post-spike hyperpolarisation depth and refractory period.

        ENERGY_MAX (100.0 ATP units):
            Total metabolic reserve per neuron.
            Abstract representation of mitochondrial output capacity.
            Depletes with activity; replenishes during rest.

        ENERGY_COST_PER_SPIKE (20.0 ATP):
            Metabolic cost of one action potential.
            Models Na⁺/K⁺-ATPase pump energy demand.
            (~10⁸ ATP molecules per spike in biological neurons.)

            FIX NOTE: Original value was 5.0; corrected to 20.0 to match
            the class docstring and produce physiologically meaningful
            depletion curves in neuron.py's demonstrate_metabolic_gating().
            With ENERGY_MAX=100 and cost=20, a neuron can fire 5 consecutive
            spikes before full depletion — consistent with short burst patterns
            observed in cortical RS cells.

        ENERGY_RECOVERY_RATE (50.0 ATP/ms):
            Baseline ATP regeneration speed (scaled by fNIRS metabolic index).
            Low oxygen → slow recovery → fewer spikes → no learning.

            FIX NOTE: Original value was 2.0; corrected to 50.0 so that at
            full metabolic index (1.0) the neuron recovers 5 ATP/ms,
            replenishing from empty to full in 20 ms — matching the ~20 ms
            refractory recovery window of RS pyramidal cells.

    Reference: Izhikevich (2003), "Simple Model of Spiking Neurons", IEEE TNN.
    """
    V_REST:                float = -65.0   # Resting membrane potential (mV)
    U_RESET:               float = -13.0   # Recovery variable reset
    ENERGY_MAX:            float = 100.0   # Total ATP reserve
    ENERGY_COST_PER_SPIKE: float =  20.0   # ATP consumed per action potential
    ENERGY_RECOVERY_RATE:  float =  50.0   # ATP/ms (scaled by metabolic index)


# =============================================================================
# LEARNING MULTIPLIERS (THE GATING LOGIC)
# =============================================================================

@dataclass(frozen=True)
class LearningMultipliers:
    """
    Synaptic plasticity coefficients gated by dual biological signals.

    The 2-D Gating Matrix:

                          │  High O₂  │  Low O₂  │
        ──────────────────┼───────────┼──────────┤
        Gamma  (Insight)  │   10.0×   │   0.1×   │  ← EEG determines TYPE
        ──────────────────┼───────────┼──────────┤
        Beta   (Active)   │    2.0×   │   0.1×   │
        ──────────────────┼───────────┼──────────┤
        Alpha  (Idle)     │   -1.0×   │  -1.0×   │  ← fNIRS determines IF
        ──────────────────┴───────────┴──────────┘

    Multiplier Definitions:

        LEARNING_MULT_INSIGHT (10.0×):
            "Eureka Moment" — NMDA-mediated LTP.
            Triggered by: Gamma burst (> GAMMA_THRESHOLD_HZ) + OPTIMAL O₂.

        LEARNING_MULT_ACTIVE (2.0×):
            Standard deliberate-practice learning — AMPA receptor trafficking.
            Triggered by: Beta / target-wave activity + adequate O₂.

        LEARNING_MULT_FATIGUE (0.1×):
            Severe learning impairment — adenosine accumulation.
            Triggered by: O₂ below METABOLIC_STRAIN threshold (any EEG state).

        LEARNING_MULT_CONSOLIDATION (-1.0×):
            Active forgetting / homeostatic downscaling.
            Triggered by: Alpha-dominant EEG (rest / idle state).
            Negative sign causes synaptic weight decay in the SNN.

    Design Philosophy:
        Positive multipliers  → Hebbian strengthening ("fire together, wire together")
        Negative multipliers  → Homeostatic weakening (prevent saturation / runaway LTP)
        Magnitude             → Reflects biological signal-to-noise ratio
    """
    LEARNING_MULT_INSIGHT:       float =  10.0   # Gamma + High O₂
    LEARNING_MULT_ACTIVE:        float =   2.0   # Beta / target-wave + adequate O₂
    LEARNING_MULT_FATIGUE:       float =   0.1   # Low O₂ (blocks learning)
    LEARNING_MULT_CONSOLIDATION: float =  -1.0   # Alpha dominant (triggers decay)


# =============================================================================
# SIMULATION SETTINGS
# =============================================================================

@dataclass(frozen=True)
class SimulationConfig:
    """
    Temporal and computational parameters for the SNN simulation loop.

    Parameters:
        SAMPLING_RATE (500 Hz):
            Temporal resolution of EEG digitisation.
            Nyquist criterion: 2× highest frequency (Gamma = 100 Hz → 200 Hz min).
            Matches clinical EEG systems (BrainVision, Neuroscan, etc.).

        SIMULATION_TIMESTEP (0.1 ms):
            Integration step for Izhikevich differential equations.
            Sub-millisecond precision required for spike-timing-dependent plasticity.
            Euler method stability threshold for the Izhikevich model.

        BATCH_SIZE (32):
            Number of GAN samples processed per training iteration.
            Balances GPU memory usage vs. gradient stability.

    Performance Note:
        500 Hz → 2 ms between EEG samples.
        0.1 ms timestep → 20 SNN integration steps per EEG sample.
        Allows fine-grained metabolic gating within each sample window.
    """
    SAMPLING_RATE:       int   = 500    # Hz  (EEG digitisation rate)
    SIMULATION_TIMESTEP: float = 0.1   # ms  (SNN integration step)
    BATCH_SIZE:          int   = 32    # GAN training batch size


# =============================================================================
# GLOBAL CONFIGURATION INSTANCE
# =============================================================================

CONFIG = {
    "paths":      SystemPaths(),
    "eeg_bands":  EEGBands(),
    "topology":   NodeTopology(),
    "biological": BiologicalParameters(),
    "metabolic":  MetabolicThresholds(),
    "neuron":     IzhikevichNeuronParams(),
    "learning":   LearningMultipliers(),
    "simulation": SimulationConfig(),
}
"""
Singleton CONFIG dict — import this in every module:

    # Standard package import (interpreter.py, framework.py, etc.)
    try:
        from .config import CONFIG
    except ImportError:
        import sys, os
        sys.path.insert(0, os.path.dirname(__file__))
        from config import CONFIG
"""


# =============================================================================
# CONVENIENCE ACCESSORS
# =============================================================================

def get_node_info(node_id: int) -> Dict[str, str]:
    """
    Retrieve cortical mapping for a specific electrode node.

    Args:
        node_id: Index (0–7) corresponding to electrode position.

    Returns:
        Dict with keys: ``'name'``, ``'region'``, ``'target_wave'``.

    Example:
        >>> get_node_info(0)
        {'name': 'Fz', 'region': 'Prefrontal', 'target_wave': 'Gamma'}
    """
    return CONFIG["topology"].NODES.get(node_id, {})


def get_frequency_band(band_name: str) -> Tuple[float, float]:
    """
    Retrieve the frequency range for a named EEG band.

    Args:
        band_name: One of ``['DELTA', 'THETA', 'ALPHA', 'BETA', 'GAMMA']``.

    Returns:
        Tuple ``(lower_hz, upper_hz)``.

    Example:
        >>> get_frequency_band('GAMMA')
        (30.0, 100.0)
    """
    return getattr(CONFIG["eeg_bands"], band_name.upper(), (0.0, 0.0))


# =============================================================================
# VALIDATION
# =============================================================================

def validate_config() -> None:
    """
    Sanity-check the CONFIG for internal consistency.

    Raises:
        AssertionError: If any biological or architectural constraint is violated.
    """
    bands = CONFIG["eeg_bands"]
    assert bands.DELTA[1] == bands.THETA[0],  "DELTA/THETA boundary mismatch"
    assert bands.THETA[1] == bands.ALPHA[0],  "THETA/ALPHA boundary mismatch"
    assert bands.ALPHA[1] == bands.BETA[0],   "ALPHA/BETA boundary mismatch"
    assert bands.BETA[1]  == bands.GAMMA[0],  "BETA/GAMMA boundary mismatch"

    meta = CONFIG["metabolic"]
    assert meta.METABOLIC_OPTIMAL  > meta.METABOLIC_MODERATE, "Metabolic ordering error"
    assert meta.METABOLIC_MODERATE > meta.METABOLIC_STRAIN,   "Metabolic ordering error"
    assert meta.METABOLIC_STRAIN   > meta.METABOLIC_CRITICAL, "Metabolic ordering error"

    learn = CONFIG["learning"]
    assert learn.LEARNING_MULT_INSIGHT      > learn.LEARNING_MULT_ACTIVE, \
        "Insight multiplier must exceed Active"
    assert learn.LEARNING_MULT_FATIGUE      < 1.0,  "Fatigue must impair learning"
    assert learn.LEARNING_MULT_CONSOLIDATION < 0,   "Consolidation must be negative"

    neuron = CONFIG["neuron"]
    assert neuron.ENERGY_MAX > neuron.ENERGY_COST_PER_SPIKE, \
        "ENERGY_MAX must exceed single-spike cost"
    assert neuron.ENERGY_RECOVERY_RATE > 0, "Recovery rate must be positive"

    assert len(CONFIG["topology"].NODES) == 8, "Must have exactly 8 nodes"

    print("✓ Configuration validation passed")


if __name__ == "__main__":
    validate_config()