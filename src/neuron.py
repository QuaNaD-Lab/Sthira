"""
src/neuron.py
=============================================================================
Project Sthira - Bio-Mimetic Spiking Neuron Layer
=============================================================================
This module implements the Izhikevich spiking neuron model with a critical
biological constraint: Metabolic Gating via ATP (Adenosine Triphosphate).

Unlike standard artificial neurons, these units cannot fire without energy.
This creates the fundamental link between fNIRS (oxygen/metabolism) and
synaptic plasticity (learning).

The Physics:
    1. Neurons spike via Izhikevich differential equations
    2. Each spike costs ATP (ENERGY_COST_PER_SPIKE)
    3. ATP regenerates based on oxygen availability (fNIRS signal)
    4. NO OXYGEN = NO ATP = NO SPIKES = NO LEARNING

This is the mechanism that enforces "you cannot learn when exhausted."

Author: Lead Neuromorphic Engineer, Project Sthira
License: Proprietary
=============================================================================
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, Optional

try:
    from .config import CONFIG          # package context: import src.neuron
except ImportError:
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from config import CONFIG           # direct context: loaded by cortex.py fallback


# =============================================================================
# IZHIKEVICH NEURON PARAMETERS
# =============================================================================

# Regular Spiking (RS) - Excitatory Pyramidal Neurons
RS_PARAMS = {
    'a': 0.02,   # Recovery time constant
    'b': 0.2,    # Sensitivity of u to subthreshold voltage
    'c': -65.0,  # After-spike reset value of v
    'd': 8.0     # After-spike increment of u
}

# Fast Spiking (FS) - Inhibitory Interneurons
FS_PARAMS = {
    'a': 0.1,    # Faster recovery
    'b': 0.2,
    'c': -65.0,
    'd': 2.0     # Smaller increment
}


# =============================================================================
# BIO-MIMETIC NEURON LAYER
# =============================================================================

class SthiraNeuronLayer(nn.Module):
    """
    Layer of Izhikevich spiking neurons with metabolic ATP gating.
    
    Architecture:
        Each neuron maintains:
            - v: Membrane potential (mV)
            - u: Recovery variable (dimensionless)
            - energy: ATP reserve (arbitrary units)
    
    Biological Constraints:
        - Spiking requires energy (ATP)
        - ATP regenerates based on oxygen (fNIRS signal)
        - Low oxygen → Low ATP → Blocked spikes → No learning
    
    Attributes:
        num_neurons: Number of neurons in the layer
        layer_type: 'excitatory' or 'inhibitory'
        v: Membrane potential tensor (mV)
        u: Recovery variable tensor
        energy: ATP energy tensor
        a, b, c, d: Izhikevich parameters
    """
    
    def __init__(
        self,
        num_neurons: int,
        layer_type: str = 'excitatory',
        device: str = 'cpu'
    ):
        """
        Initialize the spiking neuron layer.
        
        Args:
            num_neurons: Number of neurons in the layer
            layer_type: 'excitatory' (RS) or 'inhibitory' (FS)
            device: 'cpu' or 'cuda'
        """
        super(SthiraNeuronLayer, self).__init__()
        
        self.num_neurons = num_neurons
        self.layer_type = layer_type
        self.device = torch.device(device)
        
        # Select Izhikevich parameters based on neuron type
        if layer_type.lower() == 'inhibitory':
            params = FS_PARAMS
        else:
            params = RS_PARAMS
        
        self.a = params['a']
        self.b = params['b']
        self.c = params['c']
        self.d = params['d']
        
        # Extract metabolic parameters from config
        self.V_REST = CONFIG["neuron"].V_REST
        self.ENERGY_MAX = CONFIG["neuron"].ENERGY_MAX
        self.ENERGY_COST = CONFIG["neuron"].ENERGY_COST_PER_SPIKE
        self.ENERGY_RECOVERY_RATE = CONFIG["neuron"].ENERGY_RECOVERY_RATE
        
        # Initialize state tensors (will be set per batch in forward)
        # These are registered as buffers (not parameters) so they move with model
        self.register_buffer('v', torch.full((1, num_neurons), self.V_REST, dtype=torch.float32))
        self.register_buffer('u', torch.full((1, num_neurons), self.V_REST * self.b, dtype=torch.float32))
        self.register_buffer('energy', torch.full((1, num_neurons), self.ENERGY_MAX, dtype=torch.float32))
    
    def reset_state(self, batch_size: int = 1):
        """
        Reset neuron states to resting values.
        
        Args:
            batch_size: Number of parallel simulations
        """
        self.v = torch.full((batch_size, self.num_neurons), self.V_REST, 
                           dtype=torch.float32, device=self.device)
        self.u = torch.full((batch_size, self.num_neurons), self.V_REST * self.b,
                           dtype=torch.float32, device=self.device)
        self.energy = torch.full((batch_size, self.num_neurons), self.ENERGY_MAX,
                                 dtype=torch.float32, device=self.device)
    
    def forward(
        self,
        input_current: torch.Tensor,
        metabolic_index: torch.Tensor,
        dt: float = 0.1
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Simulate one timestep of neuronal dynamics with metabolic gating.
        
        The Critical Innovation - Metabolic Gating:
            Traditional spiking neurons fire whenever voltage crosses threshold.
            Sthira neurons add a second gate: ATP availability.
            
            Spike = (Voltage > Threshold) AND (Energy > Cost)
            
            This enforces the biological reality that learning requires fuel.
        
        Args:
            input_current: (batch_size, num_neurons) - Synaptic input (pA)
            metabolic_index: (batch_size, num_neurons) - Oxygen level [0, 1]
            dt: Time step in milliseconds (default 0.1 ms)
        
        Returns:
            spikes: (batch_size, num_neurons) - Boolean spike indicators
            v: (batch_size, num_neurons) - Updated membrane potentials
            energy: (batch_size, num_neurons) - Updated ATP levels
        
        Physics Pipeline:
            1. Regenerate ATP based on oxygen availability
            2. Update voltage via Izhikevich equations
            3. Detect potential spikes (v >= 30 mV)
            4. Apply metabolic gate (energy >= cost)
            5. Reset spiking neurons and deduct ATP
        """
        batch_size = input_current.size(0)
        
        # Ensure state tensors match batch size
        if self.v.size(0) != batch_size:
            self.reset_state(batch_size)
        
        # =====================================================================
        # STEP 1: ENERGY RECOVERY (ATP Regeneration)
        # =====================================================================
        # Energy regenerates proportional to oxygen availability
        # High oxygen (metabolic_index → 1.0) = Fast recovery
        # Low oxygen (metabolic_index → 0.0) = Slow/No recovery
        
        energy_regen = self.ENERGY_RECOVERY_RATE * metabolic_index * dt
        self.energy = self.energy + energy_regen
        
        # Clamp energy to maximum capacity (mitochondrial limit)
        self.energy = torch.clamp(self.energy, 0.0, self.ENERGY_MAX)
        
        # =====================================================================
        # STEP 2: VOLTAGE DYNAMICS (Izhikevich Equations)
        # =====================================================================
        # Standard Izhikevich model:
        #   dv/dt = 0.04v² + 5v + 140 - u + I
        #   du/dt = a(bv - u)
        
        # Voltage update (Euler integration)
        dv = (0.04 * self.v ** 2 + 5 * self.v + 140 - self.u + input_current) * dt
        self.v = self.v + dv
        
        # Recovery variable update
        du = self.a * (self.b * self.v - self.u) * dt
        self.u = self.u + du
        
        # =====================================================================
        # STEP 3: SPIKE DETECTION WITH METABOLIC GATING
        # =====================================================================
        # Traditional Approach (Broken):
        #   spikes = (v >= 30.0)  # Threshold crossing
        #
        # Sthira Approach (Biologically Correct):
        #   voltage_crossed = (v >= 30.0)          # Electrical condition
        #   energy_available = (energy >= cost)    # Metabolic condition
        #   spikes = voltage_crossed AND energy_available
        
        # Detect neurons that crossed voltage threshold
        voltage_threshold = 30.0
        voltage_crossed = self.v >= voltage_threshold
        
        # Check if neurons have enough ATP to fire
        energy_available = self.energy >= self.ENERGY_COST
        
        # THE METABOLIC GATE: Both conditions must be true
        # This is where fNIRS (oxygen) directly controls spiking
        spikes = voltage_crossed & energy_available
        
        # =====================================================================
        # STEP 4: SPIKE RESET AND ATP DEPLETION
        # =====================================================================
        # For neurons that successfully fired:
        #   1. Reset voltage to c (after-spike hyperpolarization)
        #   2. Increment recovery variable by d
        #   3. Deduct ATP cost (this is the key constraint)
        
        # Create spike mask for indexing
        spike_mask = spikes.float()
        
        # Reset voltage for spiking neurons
        # Use where() to conditionally update: if spike, use c, else keep v
        self.v = torch.where(spikes, torch.full_like(self.v, self.c), self.v)
        
        # Increment recovery variable for spiking neurons
        self.u = self.u + spike_mask * self.d
        
        # Deduct ATP cost (CRITICAL: This enforces metabolic constraint)
        # Neurons that fired lose energy, reducing future firing probability
        self.energy = self.energy - spike_mask * self.ENERGY_COST
        
        # Prevent negative energy (floor at 0)
        self.energy = torch.clamp(self.energy, min=0.0)
        
        return spikes, self.v, self.energy
    
    def get_state(self) -> dict:
        """
        Get current state of all neurons.
        
        Returns:
            Dictionary with v, u, energy tensors
        """
        return {
            'v': self.v.clone(),
            'u': self.u.clone(),
            'energy': self.energy.clone()
        }
    
    def set_state(self, state: dict):
        """
        Set neuron states from dictionary.
        
        Args:
            state: Dictionary with v, u, energy tensors
        """
        self.v = state['v'].clone()
        self.u = state['u'].clone()
        self.energy = state['energy'].clone()


# =============================================================================
# DEMONSTRATION: METABOLIC GATING IN ACTION
# =============================================================================

def demonstrate_metabolic_gating():
    """
    Prove that neurons stop firing when ATP depletes, even with constant input.
    
    Experimental Setup:
        - Single excitatory neuron
        - Constant input current (sufficient to cause spiking)
        - Phase 1 (0-500ms): Normal oxygen (metabolic_index = 1.0)
        - Phase 2 (500-1000ms): Zero oxygen (metabolic_index = 0.0)
    
    Expected Result:
        - Phase 1: Regular spiking, ATP fluctuates but recovers
        - Phase 2: ATP depletes, spiking stops despite continued input
        - This proves: NO OXYGEN → NO ATP → NO SPIKES → NO LEARNING
    """
    print("\n" + "=" * 80)
    print("DEMONSTRATION: METABOLIC GATING")
    print("=" * 80)
    print("Simulating neuron with oxygen cutoff at t=500ms")
    print("Expected: Spiking stops when ATP depletes, even with constant input")
    print("=" * 80 + "\n")
    
    # Simulation parameters
    num_neurons = 1
    duration_ms = 1000
    dt = 0.1  # ms
    num_steps = int(duration_ms / dt)
    oxygen_cutoff_ms = 500
    cutoff_step = int(oxygen_cutoff_ms / dt)
    
    # Create neuron layer
    neuron_layer = SthiraNeuronLayer(num_neurons=num_neurons, layer_type='excitatory')
    neuron_layer.reset_state(batch_size=1)
    
    # Input current: constant spike-inducing level
    input_current_base = 10.0  # pA (sufficient to cause spiking)
    
    # Storage for visualization
    time_points = []
    voltage_trace = []
    energy_trace = []
    spike_times = []
    
    # Run simulation
    for step in range(num_steps):
        current_time = step * dt
        
        # Generate input current (constant)
        input_current = torch.tensor([[input_current_base]], dtype=torch.float32)
        
        # Metabolic index: Normal oxygen until cutoff, then zero
        if step < cutoff_step:
            metabolic_index = torch.tensor([[1.0]], dtype=torch.float32)
        else:
            metabolic_index = torch.tensor([[0.0]], dtype=torch.float32)
        
        # Simulate one timestep
        spikes, v, energy = neuron_layer.forward(input_current, metabolic_index, dt)
        
        # Record data
        time_points.append(current_time)
        voltage_trace.append(v[0, 0].item())
        energy_trace.append(energy[0, 0].item())
        
        if spikes[0, 0]:
            spike_times.append(current_time)
    
    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Convert to numpy for plotting
    time_array = np.array(time_points)
    voltage_array = np.array(voltage_trace)
    energy_array = np.array(energy_trace)
    
    # Top plot: Voltage trace with spikes
    axes[0].plot(time_array, voltage_array, linewidth=1.5, color='darkblue', label='Membrane Potential')
    
    # Mark spikes
    if spike_times:
        spike_voltages = [30] * len(spike_times)  # Threshold voltage
        axes[0].scatter(spike_times, spike_voltages, color='red', s=50, 
                       marker='^', label='Spikes', zorder=5)
    
    # Mark oxygen cutoff
    axes[0].axvline(x=oxygen_cutoff_ms, color='orange', linestyle='--', 
                   linewidth=2, label='Oxygen Cutoff')
    axes[0].axhline(y=30, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    
    axes[0].set_ylabel('Voltage (mV)', fontsize=12, fontweight='bold')
    axes[0].set_title('Neuronal Voltage Trace: Metabolic Gating Demonstration', 
                     fontsize=14, fontweight='bold')
    axes[0].legend(loc='upper right', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(0, duration_ms)
    
    # Bottom plot: ATP energy trace
    axes[1].plot(time_array, energy_array, linewidth=2, color='green', label='ATP Energy')
    axes[1].axvline(x=oxygen_cutoff_ms, color='orange', linestyle='--', 
                   linewidth=2, label='Oxygen Cutoff')
    axes[1].axhline(y=CONFIG["neuron"].ENERGY_COST_PER_SPIKE, color='red', 
                   linestyle=':', linewidth=1.5, 
                   label=f'Spike Cost ({CONFIG["neuron"].ENERGY_COST_PER_SPIKE} ATP)')
    
    axes[1].set_xlabel('Time (ms)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('ATP Energy (units)', fontsize=12, fontweight='bold')
    axes[1].set_title('ATP Depletion and Recovery', fontsize=14, fontweight='bold')
    axes[1].legend(loc='upper right', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(0, duration_ms)
    axes[1].set_ylim(0, CONFIG["neuron"].ENERGY_MAX * 1.1)
    
    # Add annotations
    axes[0].text(250, 20, 'Phase 1: Normal Oxygen\nRegular Spiking', 
                fontsize=11, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    axes[0].text(750, 20, 'Phase 2: Zero Oxygen\nSpiking Blocked', 
                fontsize=11, bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    plt.tight_layout()
    
    # Save figure
    output_path = "neuron_demo.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Demonstration plot saved to: {output_path}")
    
    plt.close(fig)
    
    # =========================================================================
    # ANALYSIS
    # =========================================================================
    
    # Count spikes in each phase
    spikes_phase1 = sum(1 for t in spike_times if t < oxygen_cutoff_ms)
    spikes_phase2 = sum(1 for t in spike_times if t >= oxygen_cutoff_ms)
    
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Phase 1 (0-{oxygen_cutoff_ms}ms) - Normal Oxygen:")
    print(f"  Spikes: {spikes_phase1}")
    print(f"  Final ATP: {energy_array[cutoff_step-1]:.2f}")
    print(f"\nPhase 2 ({oxygen_cutoff_ms}-{duration_ms}ms) - Zero Oxygen:")
    print(f"  Spikes: {spikes_phase2}")
    print(f"  Final ATP: {energy_array[-1]:.2f}")
    print("\n" + "=" * 80)
    print("CONCLUSION")
    print("=" * 80)
    
    if spikes_phase2 == 0:
        print("✓ SUCCESS: Metabolic gating is working correctly!")
        print("  - Neuron stopped firing when ATP depleted")
        print("  - Input current remained constant, but energy gate blocked spikes")
        print("  - This proves: NO OXYGEN → NO ATP → NO SPIKES → NO LEARNING")
    else:
        print("✗ WARNING: Metabolic gating may not be working as expected")
        print(f"  - Expected 0 spikes in Phase 2, got {spikes_phase2}")
    
    print("=" * 80 + "\n")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    """
    Run the metabolic gating demonstration.
    
    This proves the core innovation of Project Sthira:
        Learning is gated by metabolism, not just computation.
    """
    demonstrate_metabolic_gating()