"""
src/train.py
=============================================================================
Project Sthira - GAN Training Engine
=============================================================================
This module implements the training loop for "The Foundry" - the generative
model that learns to synthesize biologically plausible EEG + fNIRS signals.

Training Philosophy:
    The GAN is a two-player Minimax Game:
        - Generator (G): Learns to create realistic signals
        - Discriminator (D): Learns to distinguish real from fake
    
    At Nash Equilibrium: D cannot tell real from fake (D(x) ≈ D(G(z)) ≈ 0.5)

Stability Techniques:
    - Label Smoothing: Prevents overconfident discriminator
    - Spectral Normalization: Enforces Lipschitz constraint
    - BCEWithLogitsLoss: Numerical stability (no sigmoid in model)
    - Fixed Noise Tracking: Monitor same latent point over time

Mathematical Objective:
    min_G max_D V(D,G) = E[log D(x)] + E[log(1 - D(G(z)))]

Author: Lead Machine Learning Engineer, Project Sthira
License: Proprietary
=============================================================================
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Tuple, Dict, Optional

from .config import CONFIG
from .models import FoundryGAN, weights_init, LATENT_DIM, NUM_CLASSES
from .data_loader import get_data_loaders, CognitiveState


# =============================================================================
# TRAINING HYPERPARAMETERS
# =============================================================================

LEARNING_RATE = 0.0002      # Standard for DCGAN (Radford et al., 2016)
BETA1 = 0.5                 # Adam momentum term (lower for GANs)
BETA2 = 0.999               # Adam second moment
LABEL_SMOOTHING = 0.9       # Real labels = 0.9 instead of 1.0 (prevents overconfidence)
NUM_EPOCHS_DEFAULT = 2000   # Deep convergence requires long training


# =============================================================================
# TRAINER CLASS
# =============================================================================

class BioSignalTrainer:
    """
    End-to-end training system for The Foundry GAN.
    
    Workflow:
        1. Initialize models, optimizers, loss functions
        2. Create fixed noise for tracking evolution
        3. Train via adversarial minimax game
        4. Visualize 16-channel outputs (8 EEG + 8 fNIRS)
        5. Save checkpoints and snapshots
    
    Attributes:
        foundry: FoundryGAN model
        optimizer_G: Generator optimizer
        optimizer_D: Discriminator optimizer
        criterion: Binary cross-entropy loss
        device: 'cuda' or 'cpu'
        fixed_noise: Static latent vector for visualization
        fixed_labels: Static labels (one per cognitive state)
    """
    
    def __init__(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = None,
        checkpoint_dir: str = None,
        log_dir: str = None
    ):
        """
        Initialize the training system.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (for future evaluation)
            device: 'cuda' or 'cpu' (auto-detect if None)
            checkpoint_dir: Directory to save model checkpoints
            log_dir: Directory to save training logs and snapshots
        """
        # Device configuration
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🔧 Initializing BioSignalTrainer on device: {self.device}")
        
        # Data loaders
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Directories
        self.checkpoint_dir = checkpoint_dir or CONFIG["paths"].CHECKPOINT_DIR
        self.log_dir = log_dir or CONFIG["paths"].LOG_DIR
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Initialize GAN
        self.foundry = FoundryGAN().to(self.device)
        self.foundry.apply(weights_init)
        
        # Loss function
        # BCEWithLogitsLoss = Sigmoid + BCELoss (more numerically stable)
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Optimizers
        self.optimizer_G = optim.Adam(
            self.foundry.generator.parameters(),
            lr=LEARNING_RATE,
            betas=(BETA1, BETA2)
        )
        
        self.optimizer_D = optim.Adam(
            self.foundry.discriminator.parameters(),
            lr=LEARNING_RATE,
            betas=(BETA1, BETA2)
        )
        
        # Fixed noise for consistent visualization
        # Create one sample for each cognitive state
        self.fixed_noise, self.fixed_labels = self._create_fixed_noise()
        
        # Training metrics
        self.loss_history = {
            'G_loss': [],
            'D_loss': [],
            'D_real': [],
            'D_fake': []
        }
        
        print(f"✓ Generator Parameters: {sum(p.numel() for p in self.foundry.generator.parameters()):,}")
        print(f"✓ Discriminator Parameters: {sum(p.numel() for p in self.foundry.discriminator.parameters()):,}")
        print(f"✓ Fixed noise shape: {self.fixed_noise.shape}")
        print(f"✓ Training ready")
    
    def _create_fixed_noise(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create fixed latent vectors for visualization tracking.
        
        Strategy:
            - Generate 9 samples (3 per cognitive state)
            - Use same noise throughout training
            - Allows us to see how "the same thought" evolves
        
        Returns:
            fixed_noise: (9, LATENT_DIM) tensor
            fixed_labels: (9,) tensor with [0,0,0, 1,1,1, 2,2,2]
        """
        samples_per_state = 3
        total_samples = NUM_CLASSES * samples_per_state
        
        # Generate random noise
        fixed_noise = torch.randn(total_samples, LATENT_DIM, device=self.device)
        
        # Create labels: [0,0,0, 1,1,1, 2,2,2]
        fixed_labels = torch.tensor(
            [state for state in range(NUM_CLASSES) for _ in range(samples_per_state)],
            dtype=torch.long,
            device=self.device
        )
        
        return fixed_noise, fixed_labels
    
    def train(
        self,
        num_epochs: int = NUM_EPOCHS_DEFAULT,
        sample_interval: int = 50,
        save_interval: int = 100,
        verbose: bool = True
    ):
        """
        Main training loop for the adversarial minimax game.
        
        The Minimax Game:
            Round 1: Train Discriminator (The Critic)
                - Learn to identify real signals (target = 0.9 with smoothing)
                - Learn to reject fake signals (target = 0.0)
                - Optimization: Maximize log D(x) + log(1 - D(G(z)))
            
            Round 2: Train Generator (The Artist)
                - Learn to fool the discriminator
                - Optimization: Maximize log D(G(z)) ≡ Minimize log(1 - D(G(z)))
        
        Args:
            num_epochs: Number of training epochs
            sample_interval: Epochs between visualization snapshots
            save_interval: Epochs between checkpoint saves
            verbose: Print training progress
        """
        print("\n" + "=" * 80)
        print("TRAINING THE FOUNDRY - ADVERSARIAL LEARNING")
        print("=" * 80)
        print(f"Epochs: {num_epochs}")
        print(f"Batch Size: {CONFIG['simulation'].BATCH_SIZE}")
        print(f"Learning Rate: {LEARNING_RATE}")
        print(f"Label Smoothing: {LABEL_SMOOTHING}")
        print(f"Device: {self.device}")
        print("=" * 80 + "\n")
        
        start_time = time.time()
        
        try:
            for epoch in range(1, num_epochs + 1):
                epoch_start = time.time()
                
                # Training step
                metrics = self._train_epoch()
                
                # Log metrics
                self.loss_history['G_loss'].append(metrics['G_loss'])
                self.loss_history['D_loss'].append(metrics['D_loss'])
                self.loss_history['D_real'].append(metrics['D_real'])
                self.loss_history['D_fake'].append(metrics['D_fake'])
                
                # Print progress
                if verbose and (epoch % 10 == 0 or epoch == 1):
                    elapsed = time.time() - epoch_start
                    self._print_progress(epoch, num_epochs, metrics, elapsed)
                
                # Emit heartbeat signal (Real-Time Dashboard Monitoring)
                # Save status.json every epoch so dashboard can track progress
                self._save_heartbeat(epoch, num_epochs, metrics)
                
                # Save visualization snapshot
                if epoch % sample_interval == 0:
                    self.save_snapshot(epoch)
                
                # Save model checkpoint
                if epoch % save_interval == 0:
                    self.save_checkpoint(epoch)
        
        except KeyboardInterrupt:
            print("\n\n⚠️  Training interrupted by user")
            print("💾 Saving emergency checkpoint...")
            self.save_checkpoint(epoch, emergency=True)
            print("✓ Checkpoint saved. Exiting gracefully.")
        
        total_time = time.time() - start_time
        print(f"\n{'=' * 80}")
        print(f"TRAINING COMPLETE")
        print(f"Total Time: {total_time / 3600:.2f} hours")
        print(f"Final Generator Loss: {self.loss_history['G_loss'][-1]:.4f}")
        print(f"Final Discriminator Loss: {self.loss_history['D_loss'][-1]:.4f}")
        print(f"Nash Equilibrium Check: D(x)={self.loss_history['D_real'][-1]:.3f}, D(G(z))={self.loss_history['D_fake'][-1]:.3f}")
        print(f"{'=' * 80}\n")
    
    def _train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch (one pass through the dataset).
        
        Returns:
            metrics: Dictionary with loss values and discriminator scores
        """
        self.foundry.train()
        
        epoch_G_loss = 0.0
        epoch_D_loss = 0.0
        epoch_D_real = 0.0
        epoch_D_fake = 0.0
        num_batches = 0
        
        for batch_idx, (real_signals, real_labels) in enumerate(self.train_loader):
            batch_size = real_signals.size(0)
            
            # Move data to device
            real_signals = real_signals.to(self.device)
            real_labels = real_labels.to(self.device)
            
            # =====================================================================
            # PHASE 1: TRAIN DISCRIMINATOR
            # =====================================================================
            # Objective: Maximize log D(x) + log(1 - D(G(z)))
            # =====================================================================
            
            self.optimizer_D.zero_grad()
            
            # --- Train on REAL signals ---
            # Label smoothing: Use 0.9 instead of 1.0 to prevent overconfidence
            real_validity = self.foundry.discriminator(real_signals, real_labels)
            real_labels_smooth = torch.full(
                (batch_size, 1),
                LABEL_SMOOTHING,
                dtype=torch.float,
                device=self.device
            )
            loss_D_real = self.criterion(real_validity, real_labels_smooth)
            
            # --- Train on FAKE signals ---
            # Generate fake signals
            noise = torch.randn(batch_size, LATENT_DIM, device=self.device)
            fake_signals = self.foundry.generator(noise, real_labels)
            
            # Discriminator should reject these (target = 0.0)
            fake_validity = self.foundry.discriminator(fake_signals.detach(), real_labels)
            fake_labels_zero = torch.zeros((batch_size, 1), dtype=torch.float, device=self.device)
            loss_D_fake = self.criterion(fake_validity, fake_labels_zero)
            
            # Total discriminator loss
            loss_D = loss_D_real + loss_D_fake
            loss_D.backward()
            self.optimizer_D.step()
            
            # =====================================================================
            # PHASE 2: TRAIN GENERATOR
            # =====================================================================
            # Objective: Maximize log D(G(z)) ≡ Fool the discriminator
            # =====================================================================
            
            self.optimizer_G.zero_grad()
            
            # Generate new fake signals (don't reuse the ones from discriminator training)
            noise = torch.randn(batch_size, LATENT_DIM, device=self.device)
            fake_signals = self.foundry.generator(noise, real_labels)
            
            # Try to make discriminator believe these are real (target = 1.0)
            fake_validity = self.foundry.discriminator(fake_signals, real_labels)
            real_labels_ones = torch.ones((batch_size, 1), dtype=torch.float, device=self.device)
            loss_G = self.criterion(fake_validity, real_labels_ones)
            
            loss_G.backward()
            self.optimizer_G.step()
            
            # =====================================================================
            # METRICS TRACKING
            # =====================================================================
            
            # Compute mean discriminator scores
            # D(x): How "real" the discriminator thinks real signals are
            # D(G(z)): How "real" the discriminator thinks fake signals are
            # At equilibrium, both should converge to ~0.5
            
            with torch.no_grad():
                D_real = torch.sigmoid(real_validity).mean().item()
                D_fake = torch.sigmoid(fake_validity).mean().item()
            
            # Accumulate metrics
            epoch_G_loss += loss_G.item()
            epoch_D_loss += loss_D.item()
            epoch_D_real += D_real
            epoch_D_fake += D_fake
            num_batches += 1
        
        # Average over batches
        return {
            'G_loss': epoch_G_loss / num_batches,
            'D_loss': epoch_D_loss / num_batches,
            'D_real': epoch_D_real / num_batches,
            'D_fake': epoch_D_fake / num_batches
        }
    
    def _print_progress(
        self,
        epoch: int,
        total_epochs: int,
        metrics: Dict[str, float],
        elapsed: float
    ):
        """
        Print formatted training progress.
        
        Args:
            epoch: Current epoch number
            total_epochs: Total number of epochs
            metrics: Dictionary with loss values
            elapsed: Time taken for this epoch (seconds)
        """
        print(
            f"[Epoch {epoch:4d}/{total_epochs}] "
            f"Loss_D: {metrics['D_loss']:.4f} | "
            f"Loss_G: {metrics['G_loss']:.4f} | "
            f"D(x): {metrics['D_real']:.3f} | "
            f"D(G(z)): {metrics['D_fake']:.3f} | "
            f"Time: {elapsed:.2f}s"
        )
    
    def _save_heartbeat(
        self,
        epoch: int,
        total_epochs: int,
        metrics: Dict[str, float]
    ):
        """
        Save heartbeat signal for real-time dashboard monitoring.
        
        This creates a status.json file that the dashboard can read to track
        training progress in real-time without waiting for checkpoint saves.
        
        Args:
            epoch: Current epoch number
            total_epochs: Total number of epochs
            metrics: Dictionary with current loss values
        """
        heartbeat = {
            'epoch': epoch,
            'total_epochs': total_epochs,
            'G_loss': float(metrics['G_loss']),
            'D_loss': float(metrics['D_loss']),
            'D_real': float(metrics['D_real']),
            'D_fake': float(metrics['D_fake']),
            'timestamp': time.time(),
            'status': 'training'
        }
        
        heartbeat_path = os.path.join(self.log_dir, "status.json")
        
        try:
            with open(heartbeat_path, 'w') as f:
                json.dump(heartbeat, f, indent=2)
        except Exception as e:
            # Don't crash training if heartbeat fails
            print(f"Warning: Could not save heartbeat: {e}")
    
    def save_snapshot(self, epoch: int):
        """
        Generate and save 16-channel visualization snapshot.
        
        The "16-Graph" Requirement:
            - Top 8 plots: EEG channels (Oscillatory signals)
            - Bottom 8 plots: fNIRS channels (Metabolic trends)
            - Use fixed noise to track same latent point over time
        
        Args:
            epoch: Current epoch number
        """
        self.foundry.eval()
        
        with torch.no_grad():
            # Generate signals from fixed noise
            fake_signals = self.foundry.generator(self.fixed_noise, self.fixed_labels)
            
            # Take the first sample (FOCUS state)
            sample = fake_signals[0].cpu().numpy()  # Shape: (24, 1000)
        
        # Create figure with 4x4 grid
        fig = plt.figure(figsize=(20, 12))
        gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.4, wspace=0.3)
        
        # Node names from topology
        topology = CONFIG["topology"].NODES
        node_names = [topology[i]["name"] for i in range(8)]
        
        # =====================================================================
        # TOP 8 PLOTS: EEG CHANNELS (0-7)
        # =====================================================================
        for i in range(8):
            ax = fig.add_subplot(gs[i // 4, i % 4])
            
            # Plot EEG signal
            ax.plot(sample[i], linewidth=0.8, color='darkblue', alpha=0.8)
            
            # Formatting
            ax.set_title(f"EEG: {node_names[i]} ({topology[i]['target_wave']})", fontsize=10, fontweight='bold')
            ax.set_xlabel("Time (samples)", fontsize=8)
            ax.set_ylabel("Amplitude (μV)", fontsize=8)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_ylim(-1.5, 1.5)  # Tanh output range with margin
        
        # =====================================================================
        # BOTTOM 8 PLOTS: fNIRS CHANNELS (8-15)
        # =====================================================================
        for i in range(8):
            ax = fig.add_subplot(gs[2 + i // 4, i % 4])
            
            # Plot fNIRS signal
            ax.plot(sample[8 + i], linewidth=1.0, color='darkred', alpha=0.8)
            
            # Formatting
            ax.set_title(f"fNIRS: {node_names[i]} (O₂)", fontsize=10, fontweight='bold')
            ax.set_xlabel("Time (samples)", fontsize=8)
            ax.set_ylabel("O₂ Saturation", fontsize=8)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_ylim(-1.5, 1.5)  # Tanh output range with margin
        
        # Add overall title
        fig.suptitle(
            f"Project Sthira - Bio-Signal Synthesis | Epoch {epoch}",
            fontsize=16,
            fontweight='bold',
            y=0.98
        )
        
        # Save figure
        snapshot_path = os.path.join(self.log_dir, f"epoch_{epoch:04d}.png")
        plt.savefig(snapshot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        print(f"  📸 Snapshot saved: {snapshot_path}")
    
    def save_checkpoint(self, epoch: int, emergency: bool = False):
        """
        Save model checkpoint with optimizer states.
        
        Args:
            epoch: Current epoch number
            emergency: If True, this is an emergency save (from KeyboardInterrupt)
        """
        checkpoint = {
            'epoch': epoch,
            'generator_state_dict': self.foundry.generator.state_dict(),
            'discriminator_state_dict': self.foundry.discriminator.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'optimizer_D_state_dict': self.optimizer_D.state_dict(),
            'loss_history': self.loss_history,
            'fixed_noise': self.fixed_noise,
            'fixed_labels': self.fixed_labels
        }
        
        # Determine filename
        if emergency:
            checkpoint_path = os.path.join(self.checkpoint_dir, "foundry_gan_EMERGENCY.pth")
        else:
            checkpoint_path = os.path.join(self.checkpoint_dir, f"foundry_gan_epoch_{epoch:04d}.pth")
        
        torch.save(checkpoint, checkpoint_path)
        
        # Also save as "latest" for easy loading
        latest_path = os.path.join(self.checkpoint_dir, "foundry_gan_latest.pth")
        torch.save(checkpoint, latest_path)
        
        if not emergency:
            print(f"  💾 Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.foundry.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.foundry.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        self.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
        self.loss_history = checkpoint['loss_history']
        self.fixed_noise = checkpoint['fixed_noise']
        self.fixed_labels = checkpoint['fixed_labels']
        
        epoch = checkpoint['epoch']
        print(f"✓ Loaded checkpoint from epoch {epoch}")
        return epoch
    
    def plot_training_curves(self, save_path: Optional[str] = None):
        """
        Plot training loss curves and discriminator scores.
        
        Args:
            save_path: Path to save the plot (if None, display only)
        """
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        epochs = range(1, len(self.loss_history['G_loss']) + 1)
        
        # Loss curves
        axes[0].plot(epochs, self.loss_history['G_loss'], label='Generator Loss', linewidth=2, color='blue')
        axes[0].plot(epochs, self.loss_history['D_loss'], label='Discriminator Loss', linewidth=2, color='red')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('GAN Training Losses', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # Discriminator scores (Nash equilibrium check)
        axes[1].plot(epochs, self.loss_history['D_real'], label='D(x) - Real Score', linewidth=2, color='green')
        axes[1].plot(epochs, self.loss_history['D_fake'], label='D(G(z)) - Fake Score', linewidth=2, color='orange')
        axes[1].axhline(y=0.5, color='black', linestyle='--', linewidth=1, label='Nash Equilibrium (0.5)')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Discriminator Score', fontsize=12)
        axes[1].set_title('Discriminator Performance (Nash Equilibrium Check)', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylim(0, 1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Training curves saved: {save_path}")
        else:
            plt.show()
        
        plt.close(fig)


# =============================================================================
# MAIN TRAINING SCRIPT
# =============================================================================

def main():
    """
    Main training entry point.
    """
    print("\n" + "=" * 80)
    print("PROJECT STHIRA - THE FOUNDRY GAN TRAINING")
    print("=" * 80 + "\n")
    
    # Create data loaders
    print("📦 Loading synthetic bio-signal data...")
    train_loader, val_loader = get_data_loaders(
        train_samples=5000,
        val_samples=1000,
        batch_size=CONFIG["simulation"].BATCH_SIZE,
        num_workers=4
    )
    print(f"✓ Training batches: {len(train_loader)}")
    print(f"✓ Validation batches: {len(val_loader)}")
    
    # Initialize trainer
    trainer = BioSignalTrainer(
        train_loader=train_loader,
        val_loader=val_loader
    )
    
    # Train the GAN
    trainer.train(
        num_epochs=2000,
        sample_interval=50,
        save_interval=100,
        verbose=True
    )
    
    # Plot final training curves
    curves_path = os.path.join(CONFIG["paths"].LOG_DIR, "training_curves.png")
    trainer.plot_training_curves(save_path=curves_path)
    
    print("\n✓ Training complete!")
    print(f"✓ Checkpoints saved to: {CONFIG['paths'].CHECKPOINT_DIR}")
    print(f"✓ Logs saved to: {CONFIG['paths'].LOG_DIR}")


if __name__ == "__main__":
    main()
