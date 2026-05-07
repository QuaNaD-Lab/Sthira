"""
src/models.py
=============================================================================
Project Sthira - "The Foundry" GAN Architecture
=============================================================================
This module implements a Conditional Deep Convolutional GAN (cDCGAN-1D) for
generating biologically plausible 24-channel time-series signals.

The Foundry Architecture:
    Latent Noise + Cognitive Label → Generator → Synthetic Bio-Signal
    Real/Synthetic Signal + Label → Discriminator → Validity Score

Stability Features (God-Tier):
    - Spectral Normalization: Enforces Lipschitz constraint on discriminator
    - Instance Normalization: Handles small batch sizes without artifacts
    - Conditional Architecture: Enables targeted signal generation per state

Mathematical Foundation:
    Generator: G(z, c) → x̃  where z ~ N(0,I), c ∈ {0,1,2}
    Discriminator: D(x, c) → [0,1]  with Lipschitz constant ≤ 1
    Loss: Wasserstein-like gradient behavior via spectral norm

Author: Chief AI Architect, Project Sthira
License: Proprietary
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from typing import Tuple

from .config import CONFIG


# =============================================================================
# CONSTANTS & HYPERPARAMETERS
# =============================================================================

# GAN Architecture Constants
LATENT_DIM = 100          # Dimensionality of noise vector z
LABEL_EMBED_DIM = 10      # Dimensionality of label embedding
NUM_CLASSES = 3           # FOCUS, FATIGUE, REST

# Signal Specifications
NUM_CHANNELS = 24         # 8 EEG + 8 fNIRS + 8 Derived
SIGNAL_LENGTH = 1000      # Approximately 2 seconds at 500 Hz
                          # (CONFIG.SAMPLING_RATE * 2.0)

# Architectural Hyperparameters
GENERATOR_BASE_CHANNELS = 512   # Starting channel depth for generator
DISCRIMINATOR_BASE_CHANNELS = 64  # Starting channel depth for discriminator
LEAKY_RELU_SLOPE = 0.2          # Negative slope for LeakyReLU


# =============================================================================
# WEIGHT INITIALIZATION
# =============================================================================

def weights_init(module):
    """
    Custom weight initialization for convolutional layers.
    
    Empirical Best Practice:
        - Conv layers: Normal(0, 0.02)
        - BatchNorm/InstanceNorm: Normal(1.0, 0.02) for weight, 0 for bias
    
    This initialization prevents gradient explosion/vanishing in early training.
    
    Args:
        module: PyTorch module to initialize
    
    Reference: DCGAN paper (Radford et al., 2016)
    """
    classname = module.__class__.__name__
    
    if classname.find('Conv') != -1:
        # Convolutional layers
        nn.init.normal_(module.weight.data, mean=0.0, std=0.02)
        if hasattr(module, 'bias') and module.bias is not None:
            nn.init.constant_(module.bias.data, 0)
    
    elif classname.find('BatchNorm') != -1 or classname.find('InstanceNorm') != -1:
        # Normalization layers
        nn.init.normal_(module.weight.data, mean=1.0, std=0.02)
        nn.init.constant_(module.bias.data, 0)
    
    elif classname.find('Linear') != -1:
        # Fully connected layers
        nn.init.normal_(module.weight.data, mean=0.0, std=0.02)
        if hasattr(module, 'bias') and module.bias is not None:
            nn.init.constant_(module.bias.data, 0)


# =============================================================================
# GENERATOR: LATENT SPACE → BIO-SIGNAL
# =============================================================================

class BioSignalGenerator(nn.Module):
    """
    Conditional Generator for 24-channel bio-signal synthesis.
    
    Architecture Flow:
        [z (100) + label_emb (10)] → Linear Projection → (512, 16)
        ↓ ConvTranspose1d + ReLU + InstanceNorm
        (512, 16) → (256, 32)
        ↓ ConvTranspose1d + ReLU + InstanceNorm
        (256, 32) → (128, 64)
        ↓ ConvTranspose1d + ReLU + InstanceNorm
        (128, 64) → (64, 125)
        ↓ ConvTranspose1d + ReLU + InstanceNorm
        (64, 125) → (32, 250)
        ↓ ConvTranspose1d + ReLU + InstanceNorm
        (32, 250) → (24, 1000)  [Final Output]
        ↓ Tanh activation (normalize to [-1, 1])
    
    Design Rationale:
        - InstanceNorm instead of BatchNorm: Handles batch_size=1 during inference
        - Progressive upsampling: Maintains frequency coherence
        - Tanh output: Matches normalized training data range
    """
    
    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        label_embed_dim: int = LABEL_EMBED_DIM,
        num_classes: int = NUM_CLASSES,
        num_channels: int = NUM_CHANNELS,
        signal_length: int = SIGNAL_LENGTH
    ):
        super(BioSignalGenerator, self).__init__()
        
        self.latent_dim = latent_dim
        self.label_embed_dim = label_embed_dim
        self.num_classes = num_classes
        self.num_channels = num_channels
        self.signal_length = signal_length
        
        # Label embedding layer
        self.label_embedding = nn.Embedding(
            num_embeddings=num_classes,
            embedding_dim=label_embed_dim
        )
        
        # Initial projection
        # Input: (latent_dim + label_embed_dim) = 110
        # Output: (512 channels, 16 time points)
        initial_length = 16
        self.initial_channels = GENERATOR_BASE_CHANNELS
        
        self.project = nn.Sequential(
            nn.Linear(latent_dim + label_embed_dim, self.initial_channels * initial_length),
            nn.ReLU(inplace=True)
        )
        
        # Upsampling blocks
        # We need to go from 16 → 1000 time points
        # Strategy: 16 → 32 → 64 → 125 → 250 → 1000
        
        self.upsample_blocks = nn.ModuleList([
            # Block 1: (512, 16) → (256, 32)
            self._make_upsample_block(512, 256, kernel_size=4, stride=2, padding=1),
            
            # Block 2: (256, 32) → (128, 64)
            self._make_upsample_block(256, 128, kernel_size=4, stride=2, padding=1),
            
            # Block 3: (128, 64) → (64, 125)
            # Special: (64-1) * 2 - 2(3) + 4 + 1 = 125 (with kernel=4, stride=2, padding=3, output_padding=1)
            self._make_upsample_block(128, 64, kernel_size=4, stride=2, padding=3, output_padding=1),
            
            # Block 4: (64, 125) → (32, 250)
            self._make_upsample_block(64, 32, kernel_size=4, stride=2, padding=1),
            
            # Block 5: (32, 250) → (24, 1000)
            # Special: 250 * 4 = 1000 (with kernel=4, stride=4, padding=0)
            nn.ConvTranspose1d(32, num_channels, kernel_size=4, stride=4, padding=0),
            nn.Tanh()  # Final activation: normalize to [-1, 1]
        ])
        
        self.initial_length = initial_length
    
    def _make_upsample_block(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 4,
        stride: int = 2,
        padding: int = 1,
        output_padding: int = 0
    ) -> nn.Sequential:
        """
        Create an upsampling block with ConvTranspose1d + ReLU + InstanceNorm.
        
        InstanceNorm1d rationale:
            - Normalizes each channel independently (not across batch)
            - Crucial for GAN stability with small batch sizes
            - Preserves individual sample characteristics
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Convolution kernel size
            stride: Upsampling factor
            padding: Padding to apply
            output_padding: Additional output padding for alignment
        
        Returns:
            Sequential block
        """
        return nn.Sequential(
            nn.ConvTranspose1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                output_padding=output_padding,
                bias=False  # InstanceNorm has its own bias
            ),
            nn.InstanceNorm1d(out_channels, affine=True),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Generate synthetic bio-signals conditioned on cognitive state.
        
        Args:
            noise: (batch_size, latent_dim) - Random latent vector z ~ N(0, I)
            labels: (batch_size,) - Cognitive state labels {0, 1, 2}
        
        Returns:
            generated_signals: (batch_size, num_channels, signal_length)
                               Range: [-1, 1] due to Tanh activation
        
        Example:
            >>> gen = BioSignalGenerator()
            >>> z = torch.randn(32, 100)
            >>> labels = torch.randint(0, 3, (32,))
            >>> signals = gen(z, labels)
            >>> signals.shape
            torch.Size([32, 24, 1000])
        """
        batch_size = noise.size(0)
        
        # Embed labels
        label_emb = self.label_embedding(labels)  # (batch_size, label_embed_dim)
        
        # Concatenate noise and label embedding
        combined_input = torch.cat([noise, label_emb], dim=1)  # (batch_size, 110)
        
        # Project to initial feature map
        x = self.project(combined_input)  # (batch_size, 512 * 16)
        x = x.view(batch_size, self.initial_channels, self.initial_length)  # (batch_size, 512, 16)
        
        # Apply upsampling blocks
        for block in self.upsample_blocks:
            x = block(x)
        
        return x


# =============================================================================
# DISCRIMINATOR: BIO-SIGNAL + LABEL → VALIDITY SCORE
# =============================================================================

class BioSignalDiscriminator(nn.Module):
    """
    Conditional Discriminator with Spectral Normalization (God-Tier Stability).
    
    Architecture Flow:
        [Signal (24, 1000) + Label Embedding (1, 1000)] → (25, 1000)
        ↓ SpectralNorm(Conv1d) + LeakyReLU
        (25, 1000) → (64, 250)
        ↓ SpectralNorm(Conv1d) + LeakyReLU + InstanceNorm
        (64, 250) → (128, 62)
        ↓ SpectralNorm(Conv1d) + LeakyReLU + InstanceNorm
        (128, 62) → (256, 15)
        ↓ SpectralNorm(Conv1d) + LeakyReLU + InstanceNorm
        (256, 15) → (512, 3)
        ↓ Flatten + Linear
        (512 * 3) → 1  [Validity score, no sigmoid]
    
    Spectral Normalization (The "God Mode" Feature):
        - Constrains weight matrices to have spectral norm ≤ 1
        - Enforces 1-Lipschitz continuity: ||D(x₁) - D(x₂)|| ≤ ||x₁ - x₂||
        - Prevents gradient explosion in discriminator
        - Enables stable Wasserstein-like training WITHOUT clipping
    
    Reference: Spectral Normalization for GANs (Miyato et al., 2018)
    """
    
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        num_channels: int = NUM_CHANNELS,
        signal_length: int = SIGNAL_LENGTH
    ):
        super(BioSignalDiscriminator, self).__init__()
        
        self.num_classes = num_classes
        self.num_channels = num_channels
        self.signal_length = signal_length
        
        # Label embedding layer
        # We'll expand the label to match signal length
        self.label_embedding = nn.Embedding(
            num_embeddings=num_classes,
            embedding_dim=signal_length  # One value per time point
        )
        
        # Downsampling blocks with Spectral Normalization
        # Input: (24 + 1 label channel, 1000) = (25, 1000)
        
        # Block 1: (25, 1000) → (64, 250)
        self.conv1 = spectral_norm(
            nn.Conv1d(num_channels + 1, 64, kernel_size=4, stride=4, padding=0)
        )
        self.act1 = nn.LeakyReLU(LEAKY_RELU_SLOPE, inplace=True)
        
        # Block 2: (64, 250) → (128, 62)
        self.conv2 = spectral_norm(
            nn.Conv1d(64, 128, kernel_size=4, stride=4, padding=0)
        )
        self.norm2 = nn.InstanceNorm1d(128, affine=True)
        self.act2 = nn.LeakyReLU(LEAKY_RELU_SLOPE, inplace=True)
        
        # Block 3: (128, 62) → (256, 15)
        self.conv3 = spectral_norm(
            nn.Conv1d(128, 256, kernel_size=4, stride=4, padding=0)
        )
        self.norm3 = nn.InstanceNorm1d(256, affine=True)
        self.act3 = nn.LeakyReLU(LEAKY_RELU_SLOPE, inplace=True)
        
        # Block 4: (256, 15) → (512, 3)
        self.conv4 = spectral_norm(
            nn.Conv1d(256, 512, kernel_size=5, stride=5, padding=0)
        )
        self.norm4 = nn.InstanceNorm1d(512, affine=True)
        self.act4 = nn.LeakyReLU(LEAKY_RELU_SLOPE, inplace=True)
        
        # Final classification layer
        # Input: 512 channels * 3 time points = 1536
        self.fc = spectral_norm(
            nn.Linear(512 * 3, 1)
        )
        
        # Note: No sigmoid here - we'll use BCEWithLogitsLoss for numerical stability
    
    def forward(self, signals: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Classify real vs. fake bio-signals conditioned on cognitive state.
        
        Args:
            signals: (batch_size, num_channels, signal_length) - Bio-signal tensor
            labels: (batch_size,) - Cognitive state labels {0, 1, 2}
        
        Returns:
            validity: (batch_size, 1) - Raw logits (pre-sigmoid)
                      Positive = Real, Negative = Fake
        
        Example:
            >>> disc = BioSignalDiscriminator()
            >>> signals = torch.randn(32, 24, 1000)
            >>> labels = torch.randint(0, 3, (32,))
            >>> scores = disc(signals, labels)
            >>> scores.shape
            torch.Size([32, 1])
        """
        batch_size = signals.size(0)
        
        # Embed labels and reshape to match signal dimensions
        label_emb = self.label_embedding(labels)  # (batch_size, signal_length)
        label_emb = label_emb.unsqueeze(1)  # (batch_size, 1, signal_length)
        
        # Concatenate signal with label channel
        x = torch.cat([signals, label_emb], dim=1)  # (batch_size, 25, signal_length)
        
        # Downsampling path with spectral normalization
        x = self.act1(self.conv1(x))              # (batch_size, 64, 250)
        x = self.act2(self.norm2(self.conv2(x)))  # (batch_size, 128, 62)
        x = self.act3(self.norm3(self.conv3(x)))  # (batch_size, 256, 15)
        x = self.act4(self.norm4(self.conv4(x)))  # (batch_size, 512, 3)
        
        # Flatten and classify
        x = x.view(batch_size, -1)  # (batch_size, 1536)
        validity = self.fc(x)       # (batch_size, 1)
        
        return validity


# =============================================================================
# THE FOUNDRY: COMPLETE GAN SYSTEM
# =============================================================================

class FoundryGAN(nn.Module):
    """
    Complete Conditional DCGAN system for bio-signal synthesis.
    
    Components:
        - Generator: Creates synthetic signals from noise
        - Discriminator: Validates signal authenticity
        - Weight Initialization: Prevents training instability
    
    Usage:
        >>> foundry = FoundryGAN()
        >>> foundry.apply(weights_init)  # Initialize weights
        >>> 
        >>> # Generate synthetic signals
        >>> z = torch.randn(32, 100)
        >>> labels = torch.randint(0, 3, (32,))
        >>> fake_signals = foundry.generator(z, labels)
        >>> 
        >>> # Discriminate real vs. fake
        >>> real_scores = foundry.discriminator(real_signals, labels)
        >>> fake_scores = foundry.discriminator(fake_signals, labels)
    """
    
    def __init__(self):
        super(FoundryGAN, self).__init__()
        
        self.generator = BioSignalGenerator(
            latent_dim=LATENT_DIM,
            label_embed_dim=LABEL_EMBED_DIM,
            num_classes=NUM_CLASSES,
            num_channels=NUM_CHANNELS,
            signal_length=SIGNAL_LENGTH
        )
        
        self.discriminator = BioSignalDiscriminator(
            num_classes=NUM_CLASSES,
            num_channels=NUM_CHANNELS,
            signal_length=SIGNAL_LENGTH
        )
    
    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through generator only (for inference).
        
        Args:
            noise: (batch_size, latent_dim)
            labels: (batch_size,)
        
        Returns:
            generated_signals: (batch_size, num_channels, signal_length)
        """
        return self.generator(noise, labels)
    
    def generate(
        self, 
        num_samples: int, 
        label: int, 
        device: str = 'cpu'
    ) -> torch.Tensor:
        """
        Convenience method to generate signals for a specific cognitive state.
        
        Args:
            num_samples: Number of signals to generate
            label: Cognitive state (0=FOCUS, 1=FATIGUE, 2=REST)
            device: 'cpu' or 'cuda'
        
        Returns:
            signals: (num_samples, num_channels, signal_length)
        
        Example:
            >>> foundry = FoundryGAN()
            >>> # Generate 10 FATIGUE signals
            >>> fatigue_signals = foundry.generate(num_samples=10, label=1)
        """
        self.eval()
        with torch.no_grad():
            noise = torch.randn(num_samples, LATENT_DIM, device=device)
            labels = torch.full((num_samples,), label, dtype=torch.long, device=device)
            signals = self.generator(noise, labels)
        return signals


# =============================================================================
# MODEL SUMMARY & DIAGNOSTICS
# =============================================================================

def print_model_summary():
    """
    Print architecture details and parameter counts.
    """
    foundry = FoundryGAN()
    
    print("=" * 80)
    print("THE FOUNDRY - MODEL ARCHITECTURE SUMMARY")
    print("=" * 80)
    
    # Generator summary
    gen_params = sum(p.numel() for p in foundry.generator.parameters())
    print(f"\n[GENERATOR]")
    print(f"  Input: Noise (100) + Label Embedding (10) → 110")
    print(f"  Output: 24-channel signal, 1000 time points")
    print(f"  Total Parameters: {gen_params:,}")
    print(f"  Trainable: {sum(p.numel() for p in foundry.generator.parameters() if p.requires_grad):,}")
    
    # Discriminator summary
    disc_params = sum(p.numel() for p in foundry.discriminator.parameters())
    print(f"\n[DISCRIMINATOR]")
    print(f"  Input: 24-channel signal + 1 label channel → 25 channels, 1000 time points")
    print(f"  Output: Validity score (1)")
    print(f"  Total Parameters: {disc_params:,}")
    print(f"  Trainable: {sum(p.numel() for p in foundry.discriminator.parameters() if p.requires_grad):,}")
    print(f"  Spectral Normalization: ENABLED ✓")
    
    # Total
    total_params = gen_params + disc_params
    print(f"\n[TOTAL SYSTEM]")
    print(f"  Combined Parameters: {total_params:,}")
    print(f"  Memory Footprint (FP32): ~{total_params * 4 / 1e6:.2f} MB")
    
    print("\n" + "=" * 80)
    print("STABILITY FEATURES")
    print("=" * 80)
    print("  ✓ Spectral Normalization (Discriminator)")
    print("  ✓ Instance Normalization (Generator & Discriminator)")
    print("  ✓ Conditional Architecture (Label Embedding)")
    print("  ✓ Custom Weight Initialization")
    print("  ✓ BCEWithLogitsLoss Compatible (No final sigmoid)")
    print("=" * 80)


def test_forward_pass():
    """
    Test forward pass with random inputs to verify tensor dimensions.
    """
    print("\n" + "=" * 80)
    print("TESTING FORWARD PASS")
    print("=" * 80)
    
    foundry = FoundryGAN()
    foundry.apply(weights_init)
    
    batch_size = CONFIG["simulation"].BATCH_SIZE
    
    # Generate test data
    noise = torch.randn(batch_size, LATENT_DIM)
    labels = torch.randint(0, NUM_CLASSES, (batch_size,))
    real_signals = torch.randn(batch_size, NUM_CHANNELS, SIGNAL_LENGTH)
    
    print(f"\nInput Shapes:")
    print(f"  Noise: {noise.shape}")
    print(f"  Labels: {labels.shape}")
    print(f"  Real Signals: {real_signals.shape}")
    
    # Test generator
    fake_signals = foundry.generator(noise, labels)
    print(f"\nGenerator Output:")
    print(f"  Shape: {fake_signals.shape}")
    print(f"  Range: [{fake_signals.min():.3f}, {fake_signals.max():.3f}]")
    print(f"  Expected Range: [-1, 1] (Tanh activation)")
    
    # Test discriminator on real signals
    real_scores = foundry.discriminator(real_signals, labels)
    print(f"\nDiscriminator Output (Real):")
    print(f"  Shape: {real_scores.shape}")
    print(f"  Mean Score: {real_scores.mean():.3f}")
    
    # Test discriminator on fake signals
    fake_scores = foundry.discriminator(fake_signals, labels)
    print(f"\nDiscriminator Output (Fake):")
    print(f"  Shape: {fake_scores.shape}")
    print(f"  Mean Score: {fake_scores.mean():.3f}")
    
    print("\n" + "=" * 80)
    print("✓ All forward passes successful")
    print("✓ Tensor dimensions aligned correctly")
    print("=" * 80)


if __name__ == "__main__":
    # Print model architecture
    print_model_summary()
    
    # Test forward pass
    test_forward_pass()
