"""
src/data_loader.py
=============================================================================
Project Sthira - Synthetic Bio-Signal Generator
=============================================================================
This module generates realistic EEG + fNIRS data for training "The Foundry"
GAN. Since continuous human recording is infeasible, we simulate ground-truth
biological signals using neuroscience-validated signal processing.

Architecture:
    Physics Engine → Cognitive State → 24-Channel Signal (8 EEG + 8 fNIRS + 8 Derived)
    
The generated data mimics:
    - EEG: Frequency-domain oscillations (Delta → Gamma)
    - fNIRS: Metabolic oxygen saturation levels
    - State-dependent modulation (FOCUS ≠ FATIGUE ≠ REST)

Author: Lead Data Engineer, Project Sthira
License: Proprietary
=============================================================================
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Dict, List
from enum import Enum

from .config import CONFIG


# =============================================================================
# COGNITIVE STATE DEFINITIONS
# =============================================================================

class CognitiveState(Enum):
    """
    Discrete brain states with distinct EEG/fNIRS signatures.
    
    FOCUS: High-performance cognitive work
        - EEG: Elevated Gamma (Fz) + Beta (Fp1)
        - fNIRS: High oxygen (METABOLIC_OPTIMAL)
        - Example: Solving a complex math problem
    
    FATIGUE: Resource-depleted state
        - EEG: Increased Theta globally (drowsiness marker)
        - fNIRS: Low oxygen (METABOLIC_STRAIN)
        - Example: End of a long study session
    
    REST: Relaxed wakefulness
        - EEG: Dominant Alpha (occipital, eyes-closed rhythm)
        - fNIRS: Moderate oxygen (METABOLIC_MODERATE)
        - Example: Meditation or daydreaming
    """
    FOCUS = "FOCUS"
    FATIGUE = "FATIGUE"
    REST = "REST"


# =============================================================================
# PHYSICS ENGINE: STATE-DEPENDENT SIGNAL SYNTHESIS
# =============================================================================

class BioSignalSynthesizer:
    """
    Generates biologically plausible EEG and fNIRS signals.
    
    The Physics Model:
        EEG(t) = Σ A_i * sin(2π * f_i * t + φ_i) + noise
        fNIRS(t) = metabolic_baseline + hemodynamic_drift + noise
    
    Where:
        - A_i: Band-specific amplitude (state-modulated)
        - f_i: Frequency sampled from band range
        - φ_i: Random phase (models non-phase-locked activity)
        - noise: Gaussian (models electrode impedance, EMG artifacts)
    """
    
    def __init__(self):
        self.sampling_rate = CONFIG["simulation"].SAMPLING_RATE
        self.eeg_bands = CONFIG["eeg_bands"]
        self.topology = CONFIG["topology"].NODES
        self.metabolic = CONFIG["metabolic"]
        
        # Pre-compute frequency centers for each band
        self.band_frequencies = {
            "DELTA": np.mean(self.eeg_bands.DELTA),
            "THETA": np.mean(self.eeg_bands.THETA),
            "ALPHA": np.mean(self.eeg_bands.ALPHA),
            "BETA": np.mean(self.eeg_bands.BETA),
            "GAMMA": np.mean(self.eeg_bands.GAMMA),
        }
    
    def generate_sample(
        self, 
        state: CognitiveState, 
        duration_sec: float = 2.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a single multi-channel bio-signal sample.
        
        Args:
            state: Cognitive state enum (FOCUS/FATIGUE/REST)
            duration_sec: Signal length in seconds
        
        Returns:
            eeg_data: (8, num_samples) - 8 EEG channels
            fnirs_data: (8, num_samples) - 8 fNIRS channels
        """
        num_samples = int(duration_sec * self.sampling_rate)
        time_axis = np.linspace(0, duration_sec, num_samples)
        
        # Initialize output arrays
        eeg_data = np.zeros((8, num_samples))
        fnirs_data = np.zeros((8, num_samples))
        
        # Generate state-dependent amplitude profiles
        amplitude_profile = self._get_amplitude_profile(state)
        metabolic_baseline = self._get_metabolic_baseline(state)
        
        # Generate EEG for each of the 8 nodes
        for node_id in range(8):
            eeg_data[node_id, :] = self._synthesize_eeg_channel(
                time_axis=time_axis,
                node_id=node_id,
                amplitude_profile=amplitude_profile,
                state=state
            )
        
        # Generate fNIRS for each of the 8 nodes
        for node_id in range(8):
            fnirs_data[node_id, :] = self._synthesize_fnirs_channel(
                num_samples=num_samples,
                baseline=metabolic_baseline,
                state=state
            )
        
        return eeg_data, fnirs_data
    
    def _synthesize_eeg_channel(
        self,
        time_axis: np.ndarray,
        node_id: int,
        amplitude_profile: Dict[str, float],
        state: CognitiveState
    ) -> np.ndarray:
        """
        Create a single EEG channel as a sum of band-limited oscillations.
        
        Signal Model:
            EEG = Σ_{band} A_band * sin(2π * f_band * t + φ)
        
        Args:
            time_axis: Time vector
            node_id: Electrode index (0-7)
            amplitude_profile: State-dependent amplitude map
            state: Current cognitive state
        
        Returns:
            signal: (num_samples,) EEG voltage trace (μV)
        """
        signal = np.zeros_like(time_axis)
        
        # Superposition of all frequency bands
        for band_name, base_amplitude in amplitude_profile.items():
            # Get frequency for this band
            freq = self.band_frequencies[band_name]
            
            # Add frequency jitter (biological variation)
            freq += np.random.uniform(-1.0, 1.0)
            
            # Node-specific amplitude modulation
            amplitude = base_amplitude * self._get_node_modulation(
                node_id, band_name, state
            )
            
            # Random phase (non-phase-locked activity)
            phase = np.random.uniform(0, 2 * np.pi)
            
            # Add sinusoidal component
            signal += amplitude * np.sin(2 * np.pi * freq * time_axis + phase)
        
        # Add realistic noise (sensor impedance, EMG artifacts)
        noise_level = 2.0  # μV
        signal += np.random.normal(0, noise_level, size=signal.shape)
        
        return signal
    
    def _synthesize_fnirs_channel(
        self,
        num_samples: int,
        baseline: float,
        state: CognitiveState
    ) -> np.ndarray:
        """
        Create a single fNIRS channel (hemodynamic oxygen saturation).
        
        Signal Model:
            fNIRS(t) = baseline + drift(t) + noise(t)
        
        Characteristics:
            - Slow drift (hemodynamic response ~6 sec)
            - Bounded [0, 1] (saturation percentage)
            - Higher noise than EEG (relative to signal)
        
        Args:
            num_samples: Number of time points
            baseline: Mean metabolic level
            state: Current cognitive state
        
        Returns:
            signal: (num_samples,) Oxygen saturation trace [0, 1]
        """
        # Low-frequency drift (models vasodilation/vasoconstriction)
        drift_freq = 0.1  # Hz (very slow oscillation)
        time_axis = np.linspace(0, num_samples / self.sampling_rate, num_samples)
        drift = 0.05 * np.sin(2 * np.pi * drift_freq * time_axis)
        
        # Baseline with drift
        signal = baseline + drift
        
        # Add noise (pulse artifacts, motion)
        noise_level = 0.02
        signal += np.random.normal(0, noise_level, size=signal.shape)
        
        # Clip to physiological range [0, 1]
        signal = np.clip(signal, 0.0, 1.0)
        
        return signal
    
    def _get_amplitude_profile(self, state: CognitiveState) -> Dict[str, float]:
        """
        Define base amplitude for each EEG band per cognitive state.
        
        Calibration based on empirical EEG literature:
            - Amplitudes in microvolts (μV)
            - Values represent typical scalp recordings
        
        Returns:
            Dictionary mapping band_name → amplitude (μV)
        """
        if state == CognitiveState.FOCUS:
            # High Gamma/Beta, suppressed Alpha (active cognition)
            return {
                "DELTA": 5.0,
                "THETA": 8.0,
                "ALPHA": 10.0,   # Suppressed
                "BETA": 25.0,    # Elevated
                "GAMMA": 15.0,   # Elevated
            }
        
        elif state == CognitiveState.FATIGUE:
            # High Theta (drowsiness marker), low everything else
            return {
                "DELTA": 15.0,   # Increased
                "THETA": 30.0,   # Markedly elevated
                "ALPHA": 12.0,
                "BETA": 8.0,     # Suppressed
                "GAMMA": 3.0,    # Minimal
            }
        
        elif state == CognitiveState.REST:
            # Dominant Alpha (eyes-closed, relaxed)
            return {
                "DELTA": 8.0,
                "THETA": 12.0,
                "ALPHA": 35.0,   # Dominant occipital rhythm
                "BETA": 10.0,
                "GAMMA": 5.0,
            }
        
        else:
            raise ValueError(f"Unknown state: {state}")
    
    def _get_node_modulation(
        self, 
        node_id: int, 
        band_name: str, 
        state: CognitiveState
    ) -> float:
        """
        Apply spatial modulation based on electrode location and state.
        
        Neuroscience Basis:
            - Gamma peaks at frontal (Fz) during executive function
            - Alpha peaks at occipital (O1/O2) during visual idling
            - Theta increases globally during fatigue
        
        Args:
            node_id: Electrode index (0-7)
            band_name: Frequency band ("DELTA", "THETA", etc.)
            state: Current cognitive state
        
        Returns:
            multiplier: Amplitude scaling factor
        """
        node_info = self.topology[node_id]
        node_name = node_info["name"]
        
        # Default: no modulation
        modulation = 1.0
        
        if state == CognitiveState.FOCUS:
            # Boost Gamma at prefrontal (Fz)
            if node_name == "Fz" and band_name == "GAMMA":
                modulation = 2.5
            # Boost Beta at frontal (Fp1)
            elif node_name == "Fp1" and band_name == "BETA":
                modulation = 2.0
        
        elif state == CognitiveState.REST:
            # Boost Alpha at occipital (O1, O2)
            if node_name in ["O1", "O2"] and band_name == "ALPHA":
                modulation = 3.0
        
        elif state == CognitiveState.FATIGUE:
            # Boost Theta globally (drowsiness is widespread)
            if band_name == "THETA":
                modulation = 2.0
        
        return modulation
    
    def _get_metabolic_baseline(self, state: CognitiveState) -> float:
        """
        Map cognitive state to fNIRS oxygen saturation baseline.
        
        Returns:
            baseline: Mean oxygen level [0, 1]
        """
        if state == CognitiveState.FOCUS:
            return self.metabolic.METABOLIC_OPTIMAL  # 0.85
        
        elif state == CognitiveState.FATIGUE:
            return self.metabolic.METABOLIC_STRAIN   # 0.40
        
        elif state == CognitiveState.REST:
            return self.metabolic.METABOLIC_MODERATE # 0.60
        
        else:
            raise ValueError(f"Unknown state: {state}")


# =============================================================================
# PYTORCH DATASET CLASS
# =============================================================================

class BioSignalDataset(Dataset):
    """
    PyTorch Dataset for synthetic EEG + fNIRS generation.
    
    Output Format:
        Each sample is a 24-channel tensor:
            - Channels 0-7: EEG (8 electrodes)
            - Channels 8-15: fNIRS (8 optodes)
            - Channels 16-23: Power spectral features (8 derived channels)
    
    Label Format:
        Integer encoding of cognitive state:
            0 = FOCUS
            1 = FATIGUE
            2 = REST
    """
    
    def __init__(
        self, 
        num_samples: int = 1000, 
        mode: str = "train",
        duration_sec: float = 2.0
    ):
        """
        Initialize the dataset.
        
        Args:
            num_samples: Number of samples to generate
            mode: "train" or "val" (for future train/val split logic)
            duration_sec: Length of each signal sample
        """
        self.num_samples = num_samples
        self.mode = mode
        self.duration_sec = duration_sec
        self.synthesizer = BioSignalSynthesizer()
        
        # State to label mapping
        self.state_to_label = {
            CognitiveState.FOCUS: 0,
            CognitiveState.FATIGUE: 1,
            CognitiveState.REST: 2,
        }
        
        # All possible states
        self.states = list(CognitiveState)
    
    def __len__(self) -> int:
        """Return the total number of samples."""
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Generate a single training sample.
        
        Args:
            idx: Sample index (not used, generation is random)
        
        Returns:
            signal: (24, num_timepoints) tensor
            label: Integer state label (0/1/2)
        """
        # Randomly select a cognitive state
        state = np.random.choice(self.states)
        
        # Generate raw signals
        eeg_data, fnirs_data = self.synthesizer.generate_sample(
            state=state,
            duration_sec=self.duration_sec
        )
        
        # Compute power spectral features (simplified: band power)
        psd_features = self._compute_band_power(eeg_data)
        
        # Stack into 24-channel format
        # Shape: (24, num_timepoints)
        signal = np.vstack([
            eeg_data,        # Channels 0-7
            fnirs_data,      # Channels 8-15
            psd_features     # Channels 16-23
        ])
        
        # Convert to torch tensor
        signal_tensor = torch.FloatTensor(signal)
        
        # Get label
        label = self.state_to_label[state]
        
        return signal_tensor, label
    
    def _compute_band_power(self, eeg_data: np.ndarray) -> np.ndarray:
        """
        Compute band power features for each EEG channel.
        
        Simplified implementation: Use variance in frequency bands.
        In production, this would use Welch's method or wavelet transform.
        
        Args:
            eeg_data: (8, num_samples) EEG array
        
        Returns:
            features: (8, num_samples) - smoothed band power envelope
        """
        # For simplicity, return squared signal (power proxy)
        # In real implementation, apply bandpass filters first
        power = eeg_data ** 2
        
        # Apply smoothing (moving average)
        window_size = 50
        smoothed = np.apply_along_axis(
            lambda x: np.convolve(x, np.ones(window_size)/window_size, mode='same'),
            axis=1,
            arr=power
        )
        
        return smoothed


# =============================================================================
# DATA LOADER FACTORY
# =============================================================================

def get_data_loaders(
    train_samples: int = 5000,
    val_samples: int = 1000,
    batch_size: int = None,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation DataLoaders.
    
    Args:
        train_samples: Number of training samples
        val_samples: Number of validation samples
        batch_size: Batch size (defaults to CONFIG value)
        num_workers: Number of parallel workers
    
    Returns:
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
    
    Example:
        >>> train_loader, val_loader = get_data_loaders()
        >>> for signals, labels in train_loader:
        ...     # signals: (batch_size, 24, num_timepoints)
        ...     # labels: (batch_size,)
        ...     pass
    """
    if batch_size is None:
        batch_size = CONFIG["simulation"].BATCH_SIZE
    
    # Create datasets
    train_dataset = BioSignalDataset(
        num_samples=train_samples,
        mode="train"
    )
    
    val_dataset = BioSignalDataset(
        num_samples=val_samples,
        mode="val"
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True  # Faster GPU transfer
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


# =============================================================================
# VALIDATION & VISUALIZATION
# =============================================================================

def visualize_sample(sample_idx: int = 0):
    """
    Generate and plot a single sample for debugging.
    
    Requires: matplotlib
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not installed. Skipping visualization.")
        return
    
    dataset = BioSignalDataset(num_samples=1)
    signal, label = dataset[sample_idx]
    
    state_names = {0: "FOCUS", 1: "FATIGUE", 2: "REST"}
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Plot EEG channels
    axes[0].plot(signal[:8, :].T)
    axes[0].set_title(f"EEG Channels (State: {state_names[label]})")
    axes[0].set_ylabel("Amplitude (μV)")
    axes[0].legend([f"Ch{i}" for i in range(8)], loc='upper right', ncol=4)
    
    # Plot fNIRS channels
    axes[1].plot(signal[8:16, :].T)
    axes[1].set_title("fNIRS Channels (Oxygen Saturation)")
    axes[1].set_ylabel("O₂ Saturation [0-1]")
    axes[1].legend([f"Ch{i}" for i in range(8)], loc='upper right', ncol=4)
    
    # Plot power features
    axes[2].plot(signal[16:24, :].T)
    axes[2].set_title("Power Spectral Features")
    axes[2].set_ylabel("Power (μV²)")
    axes[2].set_xlabel("Time (samples)")
    axes[2].legend([f"Ch{i}" for i in range(8)], loc='upper right', ncol=4)
    
    plt.tight_layout()
    plt.savefig("sample_biosignal.png", dpi=150)
    print(f"✓ Sample visualization saved to sample_biosignal.png")


if __name__ == "__main__":
    # Test data generation
    print("=== Testing BioSignal Data Loader ===\n")
    
    # Create a small test dataset
    test_dataset = BioSignalDataset(num_samples=10)
    print(f"Dataset size: {len(test_dataset)}")
    
    # Generate one sample
    signal, label = test_dataset[0]
    print(f"Signal shape: {signal.shape}")
    print(f"Label: {label}")
    
    # Test data loaders
    train_loader, val_loader = get_data_loaders(
        train_samples=100,
        val_samples=20,
        batch_size=16
    )
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Test one batch
    for batch_signals, batch_labels in train_loader:
        print(f"\nBatch signal shape: {batch_signals.shape}")
        print(f"Batch labels shape: {batch_labels.shape}")
        print(f"Label distribution: {batch_labels.unique(return_counts=True)}")
        break
    
    print("\n✓ All tests passed")
    
    # Optional: visualize
    visualize_sample()
