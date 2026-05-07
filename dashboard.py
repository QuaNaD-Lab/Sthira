"""
dashboard.py
=============================================================================
Project Sthira - Real-Time Bio-Mimetic Digital Twin Dashboard
=============================================================================
This module monitors the ACTUAL training process by reading checkpoints and
logs produced by train.py. It shows real training metrics and synthesizes
bio-signals using the currently trained model.

Features:
    - Auto-refresh every 60 seconds (graph updates in-place, no duplicates)
    - Dark theme with bright, visible nodes and white skull lines
    - Anatomically accurate 10-20 EEG system positioning
    - Real-time multi-line signal graphs (like the reference image)
    - Single graphs that UPDATE (not create new ones each refresh)

Author: Lead Frontend Engineer, Project Sthira
License: Proprietary
=============================================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import os
import json
from datetime import datetime, timedelta
from collections import deque
import torch
import glob

# Import Project Sthira modules
from src.config import CONFIG
from src.models import FoundryGAN, LATENT_DIM


# =============================================================================
# CONFIGURATION
# =============================================================================

REFRESH_INTERVAL = 60  # Refresh every 60 seconds
CHECKPOINT_DIR = CONFIG["paths"].CHECKPOINT_DIR
LOG_DIR = CONFIG["paths"].LOG_DIR


# =============================================================================
# 3D HEAD TOPOLOGY - PROPER 10-20 SYSTEM
# =============================================================================

NODE_POSITIONS_3D = {
    0: {"name": "Fz", "pos": (0.0, 0.65, 0.75), "region": "Prefrontal", "color": "#00D9FF"},
    1: {"name": "Fp1", "pos": (-0.25, 0.85, 0.5), "region": "Frontal", "color": "#FF00FF"},
    2: {"name": "C3", "pos": (-0.75, 0.0, 0.65), "region": "Motor Left", "color": "#FFFF00"},
    3: {"name": "C4", "pos": (0.75, 0.0, 0.65), "region": "Motor Right", "color": "#FF4444"},
    4: {"name": "Pz", "pos": (0.0, -0.65, 0.75), "region": "Parietal", "color": "#00FF88"},
    5: {"name": "T7", "pos": (-0.95, 0.0, 0.3), "region": "Temporal", "color": "#FF8800"},
    6: {"name": "O1", "pos": (-0.35, -0.85, 0.35), "region": "Occipital Left", "color": "#FF0088"},
    7: {"name": "O2", "pos": (0.35, -0.85, 0.35), "region": "Occipital Right", "color": "#88FF00"}
}


# =============================================================================
# STREAMLIT CONFIG - DARK THEME
# =============================================================================

st.set_page_config(
    page_title="Project Sthira - Training Monitor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Dark theme */
    .stApp {
        background-color: #0E1117;
    }
    
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #00D9FF;
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 0 0 10px rgba(0, 217, 255, 0.5);
    }
    
    .warning-box {
        background-color: #2A1F1F;
        border-left: 5px solid #FF9800;
        padding: 1rem;
        margin: 1rem 0;
        color: #FFFFFF;
    }
    
    .success-box {
        background-color: #1F2A1F;
        border-left: 5px solid #4CAF50;
        padding: 1rem;
        margin: 1rem 0;
        color: #FFFFFF;
    }
    
    .info-box {
        background-color: #1F2A2A;
        border-left: 5px solid #2196F3;
        padding: 1rem;
        margin: 1rem 0;
        color: #FFFFFF;
    }
    
    /* Make metric text visible */
    [data-testid="stMetricValue"] {
        color: #00D9FF;
    }
    
    [data-testid="stMetricLabel"] {
        color: #AAAAAA;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================

def init_session_state():
    """Initialize session state for persistent graph updates."""
    if 'last_refresh' not in st.session_state:
        st.session_state.last_refresh = time.time()
    if 'refresh_counter' not in st.session_state:
        st.session_state.refresh_counter = 0


# =============================================================================
# TRAINING PROGRESS READER
# =============================================================================

def get_latest_checkpoint():
    """Find the most recent checkpoint file."""
    checkpoint_files = glob.glob(os.path.join(CHECKPOINT_DIR, "foundry_gan_epoch_*.pth"))
    
    if not checkpoint_files:
        latest_path = os.path.join(CHECKPOINT_DIR, "foundry_gan_latest.pth")
        if os.path.exists(latest_path):
            return latest_path
        return None
    
    latest_checkpoint = max(checkpoint_files, key=os.path.getmtime)
    return latest_checkpoint


def load_training_info(checkpoint_path):
    """Load training information from checkpoint."""
    if checkpoint_path is None:
        return None
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        info = {
            'epoch': checkpoint.get('epoch', 0),
            'loss_history': checkpoint.get('loss_history', {}),
            'checkpoint_path': checkpoint_path,
            'checkpoint_time': datetime.fromtimestamp(os.path.getmtime(checkpoint_path))
        }
        
        return info
    except Exception as e:
        st.error(f"Error loading checkpoint: {e}")
        return None


def estimate_training_start_time(checkpoint_time, epoch, epochs_per_hour=10):
    """Estimate when training started based on current epoch."""
    hours_elapsed = epoch / epochs_per_hour
    start_time = checkpoint_time - timedelta(hours=hours_elapsed)
    return start_time


def get_training_metrics():
    """Get current training metrics from heartbeat signal and checkpoints."""
    heartbeat_path = os.path.join(LOG_DIR, "status.json")
    
    heartbeat_data = None
    if os.path.exists(heartbeat_path):
        try:
            with open(heartbeat_path, 'r') as f:
                heartbeat_data = json.load(f)
        except Exception as e:
            pass
    
    checkpoint_path = get_latest_checkpoint()
    checkpoint_info = load_training_info(checkpoint_path) if checkpoint_path else None
    
    if heartbeat_data:
        epoch = heartbeat_data['epoch']
        heartbeat_time = datetime.fromtimestamp(heartbeat_data['timestamp'])
        
        time_since_heartbeat = datetime.now() - heartbeat_time
        status = 'TRAINING' if time_since_heartbeat < timedelta(minutes=2) else 'PAUSED'
        
        training_start = estimate_training_start_time(heartbeat_time, epoch)
        training_duration = heartbeat_time - training_start
        
        loss_history = checkpoint_info['loss_history'] if checkpoint_info else {}
        
        return {
            'status': status,
            'epoch': epoch,
            'total_epochs': heartbeat_data['total_epochs'],
            'g_loss': heartbeat_data['G_loss'],
            'd_loss': heartbeat_data['D_loss'],
            'd_real': heartbeat_data['D_real'],
            'd_fake': heartbeat_data['D_fake'],
            'checkpoint_time': heartbeat_time,
            'training_start': training_start,
            'training_duration': training_duration,
            'loss_history': loss_history
        }
    
    if checkpoint_path is None:
        return {
            'status': 'NOT_STARTED',
            'epoch': 0,
            'total_epochs': 2000,
            'g_loss': 0.0,
            'd_loss': 0.0,
            'd_real': 0.0,
            'd_fake': 0.0,
            'checkpoint_time': None,
            'training_start': None,
            'training_duration': timedelta(0),
            'loss_history': {}
        }
    
    info = checkpoint_info
    
    if info is None:
        return {'status': 'ERROR'}
    
    loss_history = info['loss_history']
    epoch = info['epoch']
    
    g_loss = loss_history.get('G_loss', [0])[-1] if loss_history.get('G_loss') else 0.0
    d_loss = loss_history.get('D_loss', [0])[-1] if loss_history.get('D_loss') else 0.0
    d_real = loss_history.get('D_real', [0])[-1] if loss_history.get('D_real') else 0.0
    d_fake = loss_history.get('D_fake', [0])[-1] if loss_history.get('D_fake') else 0.0
    
    checkpoint_time = info['checkpoint_time']
    training_start = estimate_training_start_time(checkpoint_time, epoch)
    training_duration = checkpoint_time - training_start
    
    time_since_update = datetime.now() - checkpoint_time
    status = 'TRAINING' if time_since_update < timedelta(minutes=10) else 'PAUSED'
    
    return {
        'status': status,
        'epoch': epoch,
        'total_epochs': 2000,
        'g_loss': g_loss,
        'd_loss': d_loss,
        'd_real': d_real,
        'd_fake': d_fake,
        'checkpoint_time': checkpoint_time,
        'training_start': training_start,
        'training_duration': training_duration,
        'loss_history': loss_history
    }


# =============================================================================
# MODEL LOADING
# =============================================================================

@st.cache_resource
def load_model():
    """Load the trained GAN model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FoundryGAN().to(device)
    model.eval()
    
    checkpoint_path = get_latest_checkpoint()
    
    if checkpoint_path:
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.generator.load_state_dict(checkpoint['generator_state_dict'])
            st.success(f"✓ Loaded model from epoch {checkpoint.get('epoch', '?')}")
        except Exception as e:
            st.warning(f"⚠️ Could not load checkpoint: {e}")
    else:
        st.warning("⚠️ No checkpoint found. Using untrained model.")
    
    return model, device


# =============================================================================
# SIGNAL GENERATION
# =============================================================================

def generate_full_signal(model, device, cognitive_state="FOCUS"):
    """Generate complete bio-signal from trained model (all timepoints)."""
    state_map = {"FOCUS": 0, "FATIGUE": 1, "REST": 2}
    label = state_map.get(cognitive_state, 0)
    
    with torch.no_grad():
        noise = torch.randn(1, LATENT_DIM, device=device)
        labels = torch.tensor([label], dtype=torch.long, device=device)
        signal = model.generator(noise, labels)
        signal = signal.squeeze(0).cpu().numpy()
    
    eeg_signals = signal[0:8, :] * 50.0
    fnirs_signals = (signal[8:16, :] + 1.0) / 2.0
    fnirs_signals = np.clip(fnirs_signals, 0.0, 1.0)
    
    return eeg_signals, fnirs_signals


def generate_signal_snapshot(model, device, cognitive_state="FOCUS"):
    """Generate bio-signal snapshot (single timepoint) for 3D head."""
    eeg_signals, fnirs_signals = generate_full_signal(model, device, cognitive_state)
    
    timepoint = eeg_signals.shape[1] // 2
    eeg_values = eeg_signals[:, timepoint]
    fnirs_values = fnirs_signals[:, timepoint]
    
    return eeg_values, fnirs_values


# =============================================================================
# 3D HEAD VISUALIZATION - DARK THEME WITH BRIGHT NODES
# =============================================================================

def create_anatomical_skull():
    """Create anatomically accurate skull."""
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    
    x = 0.75 * np.outer(np.cos(u), np.sin(v))
    y = 0.85 * np.outer(np.sin(u), np.sin(v))
    z = 0.95 * np.outer(np.ones(np.size(u)), np.cos(v))
    
    z = np.where(z < -0.4, -0.4, z)
    
    front_mask = (y > 0.6) & (z > -0.2) & (z < 0.3)
    y = np.where(front_mask, y * 1.1, y)
    
    return x, y, z


def create_3d_head(eeg_values, oxygen_values):
    """Create anatomically accurate 3D head with dark theme and bright nodes."""
    fig = go.Figure()
    
    # Dark skull surface with subtle transparency
    x_skull, y_skull, z_skull = create_anatomical_skull()
    
    fig.add_trace(go.Surface(
        x=x_skull, y=y_skull, z=z_skull,
        opacity=0.15,
        colorscale=[[0, 'rgb(30,30,40)'], [1, 'rgb(50,50,60)']],
        showscale=False,
        hoverinfo='skip',
        lighting=dict(ambient=0.7, diffuse=0.6, specular=0.1),
        contours=dict(x=dict(show=False), y=dict(show=False), z=dict(show=False))
    ))
    
    # Anatomical landmarks - BRIGHT WHITE
    landmarks = {
        'nasion': (0.0, 0.95, 0.35),
        'inion': (0.0, -0.95, 0.0),
        'left_ear': (-0.95, 0.0, 0.2),
        'right_ear': (0.95, 0.0, 0.2)
    }
    
    # Nasion - bright white
    fig.add_trace(go.Scatter3d(
        x=[landmarks['nasion'][0]], y=[landmarks['nasion'][1]], z=[landmarks['nasion'][2]],
        mode='markers+text',
        marker=dict(size=6, color='white', symbol='diamond'),
        text=['Nasion'], textposition='top center',
        textfont=dict(size=9, color='white'),
        showlegend=False
    ))
    
    # Inion - bright white
    fig.add_trace(go.Scatter3d(
        x=[landmarks['inion'][0]], y=[landmarks['inion'][1]], z=[landmarks['inion'][2]],
        mode='markers+text',
        marker=dict(size=6, color='white', symbol='diamond'),
        text=['Inion'], textposition='bottom center',
        textfont=dict(size=9, color='white'),
        showlegend=False
    ))
    
    # Ears - bright white
    fig.add_trace(go.Scatter3d(
        x=[landmarks['left_ear'][0], landmarks['right_ear'][0]],
        y=[landmarks['left_ear'][1], landmarks['right_ear'][1]],
        z=[landmarks['left_ear'][2], landmarks['right_ear'][2]],
        mode='markers',
        marker=dict(size=8, color='white', symbol='square'),
        showlegend=False
    ))
    
    # Midline curve - BRIGHT WHITE
    midline_y = np.linspace(landmarks['nasion'][1], landmarks['inion'][1], 50)
    midline_x = np.zeros(50)
    sqrt_arg = 1 - (midline_y / 0.85) ** 2
    sqrt_arg = np.clip(sqrt_arg, 0, None)
    midline_z = 0.95 * np.sqrt(sqrt_arg)
    
    fig.add_trace(go.Scatter3d(
        x=midline_x, y=midline_y, z=midline_z,
        mode='lines',
        line=dict(color='white', width=3),
        hoverinfo='skip',
        showlegend=False
    ))
    
    # Circumference curve - BRIGHT WHITE
    circ_angle = np.linspace(np.pi, 0, 50)
    circ_x = 0.75 * np.cos(circ_angle)
    circ_y = np.zeros(50)
    circ_z = 0.95 * np.sin(circ_angle)
    
    fig.add_trace(go.Scatter3d(
        x=circ_x, y=circ_y, z=circ_z,
        mode='lines',
        line=dict(color='white', width=3),
        hoverinfo='skip',
        showlegend=False
    ))
    
    # Electrodes - SUPER BRIGHT, NEON COLORS
    x_coords = [NODE_POSITIONS_3D[i]["pos"][0] for i in range(8)]
    y_coords = [NODE_POSITIONS_3D[i]["pos"][1] for i in range(8)]
    z_coords = [NODE_POSITIONS_3D[i]["pos"][2] for i in range(8)]
    names = [NODE_POSITIONS_3D[i]["name"] for i in range(8)]
    colors = [NODE_POSITIONS_3D[i]["color"] for i in range(8)]
    
    sizes = 20 + oxygen_values * 35  # Big, visible nodes
    
    hover_texts = [
        f"<b>{names[i]}</b><br>Region: {NODE_POSITIONS_3D[i]['region']}<br>"
        f"EEG: {eeg_values[i]:.2f} μV<br>O₂: {oxygen_values[i]*100:.1f}%"
        for i in range(8)
    ]
    
    fig.add_trace(go.Scatter3d(
        x=x_coords, y=y_coords, z=z_coords,
        mode='markers+text',
        marker=dict(
            size=sizes, 
            color=colors,
            line=dict(color='white', width=3),
            opacity=1.0
        ),
        text=names, textposition='top center',
        textfont=dict(size=13, color='white', family='Arial Black'),
        hovertext=hover_texts, hoverinfo='text',
        showlegend=False
    ))
    
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-1.2, 1.2]),
            yaxis=dict(visible=False, range=[-1.2, 1.2]),
            zaxis=dict(visible=False, range=[-0.6, 1.2]),
            aspectmode='manual',
            aspectratio=dict(x=1, y=1.1, z=1.2),
            camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0)),
            bgcolor='rgb(14, 17, 23)'
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        title={
            'text': "🧠 Anatomical Head Model (10-20 EEG System)",
            'font': {'color': '#00D9FF', 'size': 16}
        },
        height=550,
        showlegend=False,
        paper_bgcolor='rgb(14, 17, 23)',
        plot_bgcolor='rgb(14, 17, 23)'
    )
    
    return fig


# =============================================================================
# REAL-TIME SIGNAL PLOTTING - MULTI-LINE STYLE (UPDATES IN PLACE)
# =============================================================================

def create_multiline_eeg_plot(eeg_signals):
    """Create multi-line EEG plot (all channels on one graph) that updates in place."""
    fig = go.Figure()
    
    time_axis = np.linspace(0, 60, eeg_signals.shape[1])  # 60 seconds
    
    # Add all 8 EEG channels
    for i in range(8):
        node_name = NODE_POSITIONS_3D[i]["name"]
        node_color = NODE_POSITIONS_3D[i]["color"]
        
        fig.add_trace(go.Scatter(
            x=time_axis,
            y=eeg_signals[i],
            mode='lines',
            name=node_name,
            line=dict(color=node_color, width=2),
            hovertemplate=f'<b>{node_name}</b><br>Time: %{{x:.1f}}s<br>Amplitude: %{{y:.2f}} μV'
        ))
    
    fig.update_layout(
        title={
            'text': '⚡ Real-Time EEG Monitor',
            'font': {'size': 20, 'color': '#00D9FF'}
        },
        xaxis_title='Time (seconds)',
        yaxis_title='Amplitude (μV)',
        height=500,
        template='plotly_dark',
        paper_bgcolor='rgb(14, 17, 23)',
        plot_bgcolor='rgb(20, 23, 30)',
        font=dict(color='white', size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=11)
        ),
        hovermode='x unified',
        xaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)', range=[-60, 60])
    )
    
    return fig


def create_multiline_fnirs_plot(fnirs_signals):
    """Create multi-line fNIRS plot (all channels on one graph) that updates in place."""
    fig = go.Figure()
    
    time_axis = np.linspace(0, 60, fnirs_signals.shape[1])  # 60 seconds
    
    # Add all 8 fNIRS channels
    for i in range(8):
        node_name = NODE_POSITIONS_3D[i]["name"]
        node_color = NODE_POSITIONS_3D[i]["color"]
        
        fig.add_trace(go.Scatter(
            x=time_axis,
            y=fnirs_signals[i] * 100,  # Convert to percentage
            mode='lines',
            name=node_name,
            line=dict(color=node_color, width=2),
            hovertemplate=f'<b>{node_name}</b><br>Time: %{{x:.1f}}s<br>O₂: %{{y:.1f}}%'
        ))
    
    fig.update_layout(
        title={
            'text': '🫁 Real-Time fNIRS Monitor',
            'font': {'size': 20, 'color': '#FF6B9D'}
        },
        xaxis_title='Time (seconds)',
        yaxis_title='O₂ Saturation (%)',
        height=500,
        template='plotly_dark',
        paper_bgcolor='rgb(14, 17, 23)',
        plot_bgcolor='rgb(20, 23, 30)',
        font=dict(color='white', size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=11)
        ),
        hovermode='x unified',
        xaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.1)', range=[0, 100])
    )
    
    return fig


# =============================================================================
# TRAINING PROGRESS CHARTS
# =============================================================================

def create_training_progress_chart(metrics):
    """Create training loss curves."""
    loss_history = metrics.get('loss_history', {})
    
    if not loss_history or not loss_history.get('G_loss'):
        return None
    
    fig = go.Figure()
    
    epochs = list(range(1, len(loss_history['G_loss']) + 1))
    
    fig.add_trace(go.Scatter(
        x=epochs, y=loss_history['G_loss'],
        mode='lines', name='Generator Loss',
        line=dict(color='#00D9FF', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=epochs, y=loss_history['D_loss'],
        mode='lines', name='Discriminator Loss',
        line=dict(color='#FF6B9D', width=2)
    ))
    
    fig.update_layout(
        title={
            'text': "📈 Training Loss History",
            'font': {'color': 'white'}
        },
        xaxis_title="Epoch",
        yaxis_title="Loss",
        height=400,
        hovermode='x unified',
        template='plotly_dark',
        paper_bgcolor='rgb(14, 17, 23)',
        plot_bgcolor='rgb(20, 23, 30)',
        font=dict(color='white')
    )
    
    return fig


def create_nash_equilibrium_chart(metrics):
    """Create Nash equilibrium monitoring chart."""
    loss_history = metrics.get('loss_history', {})
    
    if not loss_history or not loss_history.get('D_real'):
        return None
    
    fig = go.Figure()
    
    epochs = list(range(1, len(loss_history['D_real']) + 1))
    
    fig.add_trace(go.Scatter(
        x=epochs, y=loss_history['D_real'],
        mode='lines', name='D(x) - Real Score',
        line=dict(color='#00FF88', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=epochs, y=loss_history['D_fake'],
        mode='lines', name='D(G(z)) - Fake Score',
        line=dict(color='#FF8800', width=2)
    ))
    
    fig.add_hline(y=0.5, line_dash="dash", line_color="white", 
                   annotation_text="Nash Equilibrium (0.5)")
    
    fig.update_layout(
        title={
            'text': "⚖️ Nash Equilibrium Monitor",
            'font': {'color': 'white'}
        },
        xaxis_title="Epoch",
        yaxis_title="Discriminator Score",
        yaxis_range=[0, 1],
        height=400,
        hovermode='x unified',
        template='plotly_dark',
        paper_bgcolor='rgb(14, 17, 23)',
        plot_bgcolor='rgb(20, 23, 30)',
        font=dict(color='white')
    )
    
    return fig


# =============================================================================
# MAIN DASHBOARD
# =============================================================================

def main():
    """Main dashboard - refreshes every 60 seconds, graphs update in place."""
    
    # Initialize session state
    init_session_state()
    
    st.markdown('<h1 class="main-header">🧠 Project Sthira - Training Monitor</h1>', 
                unsafe_allow_html=True)
    st.markdown("---")
    
    # Get training metrics
    metrics = get_training_metrics()
    
    # Load model
    model, device = load_model()
    
    # SIDEBAR
    with st.sidebar:
        st.header("📊 Training Status")
        
        status = metrics['status']
        
        if status == 'NOT_STARTED':
            st.info("⏸️ Training not started")
            st.caption("No checkpoints found")
        elif status == 'TRAINING':
            st.success("🟢 Training Active")
            st.caption(f"Last update: {metrics['checkpoint_time'].strftime('%H:%M:%S')}")
        elif status == 'PAUSED':
            st.warning("⏸️ Training Paused")
            st.caption(f"Last checkpoint: {metrics['checkpoint_time'].strftime('%H:%M:%S')}")
        elif status == 'ERROR':
            st.error("🔴 Error Loading Data")
        
        st.markdown("---")
        
        if metrics['status'] != 'NOT_STARTED':
            st.metric("Current Epoch", f"{metrics['epoch']:,} / {metrics['total_epochs']:,}")
            
            progress = metrics['epoch'] / metrics['total_epochs']
            st.progress(progress)
            
            st.markdown("---")
            
            st.subheader("⏱️ Training Time")
            if metrics['training_start']:
                st.caption(f"🟢 Started: {metrics['training_start'].strftime('%Y-%m-%d %H:%M')}")
            
            if metrics['training_duration']:
                hours = int(metrics['training_duration'].total_seconds() // 3600)
                minutes = int((metrics['training_duration'].total_seconds() % 3600) // 60)
                st.metric("Duration", f"{hours}h {minutes}m")
        
        st.markdown("---")
        
        st.subheader("🎯 Bio-Signal Preview")
        cognitive_state = st.selectbox("State", ["FOCUS", "FATIGUE", "REST"])
        
        st.markdown("---")
        
        st.caption(f"Device: {device}")
        st.caption(f"Auto-refresh: {REFRESH_INTERVAL}s")
        st.caption(f"Refresh count: {st.session_state.refresh_counter}")
        st.caption(f"Last refresh: {datetime.now().strftime('%H:%M:%S')}")
    
    # MAIN CONTENT
    if metrics['status'] == 'NOT_STARTED':
        st.markdown(
            '<div class="info-box">'
            'ℹ️ <b>Waiting for Training to Start</b><br>'
            'Run <code>python -m src.train</code> to begin training. '
            'This dashboard will automatically detect and display training progress.'
            '</div>',
            unsafe_allow_html=True
        )
        
        st.info("💡 The dashboard will automatically refresh every 60 seconds to check for new training data.")
        
    else:
        # Training metrics
        col1, col2, col3, col4 = st.columns(4)
        
        col1.metric("Generator Loss", f"{metrics['g_loss']:.4f}")
        col2.metric("Discriminator Loss", f"{metrics['d_loss']:.4f}")
        col3.metric("D(x) Real", f"{metrics['d_real']:.3f}")
        col4.metric("D(G(z)) Fake", f"{metrics['d_fake']:.3f}")
        
        # Nash equilibrium status
        d_real = metrics['d_real']
        d_fake = metrics['d_fake']
        
        if abs(d_real - 0.5) < 0.1 and abs(d_fake - 0.5) < 0.1:
            st.markdown(
                '<div class="success-box">'
                '✅ <b>Nash Equilibrium Achieved!</b><br>'
                f'D(x)={d_real:.3f} and D(G(z))={d_fake:.3f} are both near 0.5. '
                'The generator and discriminator are perfectly balanced.'
                '</div>',
                unsafe_allow_html=True
            )
        elif d_real > 0.8:
            st.markdown(
                '<div class="warning-box">'
                '⚠️ <b>Discriminator Too Strong</b><br>'
                f'D(x)={d_real:.3f} is too high. The discriminator is dominating. '
                'Generator needs more training.'
                '</div>',
                unsafe_allow_html=True
            )
        
        st.markdown("---")
        
        # Charts
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            loss_fig = create_training_progress_chart(metrics)
            if loss_fig:
                st.plotly_chart(loss_fig, use_container_width=True, key=f'loss_chart')
        
        with col_chart2:
            nash_fig = create_nash_equilibrium_chart(metrics)
            if nash_fig:
                st.plotly_chart(nash_fig, use_container_width=True, key=f'nash_chart')
        
        st.markdown("---")
        
        # Generate bio-signals
        st.subheader("🧠 Current Model Output")
        
        # Generate signals
        eeg_signals, fnirs_signals = generate_full_signal(model, device, cognitive_state)
        eeg_values, fnirs_values = generate_signal_snapshot(model, device, cognitive_state)
        
        # Layout: Head on left, Stats on right
        col_head, col_stats = st.columns([2, 1])
        
        with col_head:
            head_fig = create_3d_head(eeg_values, fnirs_values)
            st.plotly_chart(head_fig, use_container_width=True, key=f'head_3d')
        
        with col_stats:
            st.markdown("### 📊 Signal Statistics")
            
            st.markdown("**⚡ EEG Metrics**")
            st.metric("Max Amplitude", f"{np.max(np.abs(eeg_values)):.1f} μV")
            st.metric("Avg Amplitude", f"{np.mean(np.abs(eeg_values)):.1f} μV")
            st.metric("Signal Range", f"{np.ptp(eeg_values):.1f} μV")
            
            st.markdown("---")
            
            st.markdown("**🫁 fNIRS Metrics**")
            avg_oxygen = np.mean(fnirs_values)
            st.metric("Avg O₂", f"{avg_oxygen*100:.1f}%")
            st.metric("Min O₂", f"{np.min(fnirs_values)*100:.1f}%")
            st.metric("Max O₂", f"{np.max(fnirs_values)*100:.1f}%")
            
            st.markdown("---")
            
            # Learning status
            if avg_oxygen >= CONFIG["metabolic"].METABOLIC_OPTIMAL:
                st.success("✅ INSIGHT MODE")
            elif avg_oxygen >= CONFIG["metabolic"].METABOLIC_MODERATE:
                st.info("ℹ️ ACTIVE LEARNING")
            elif avg_oxygen >= CONFIG["metabolic"].METABOLIC_STRAIN:
                st.warning("⚠️ IMPAIRED")
            else:
                st.error("🔴 BLOCKED")
        
        st.markdown("---")
        
        # Multi-line signal plots (UPDATE IN PLACE - single graphs)
        st.subheader("📊 Live Bio-Signal Monitoring")
        
        # EEG multi-line plot
        eeg_fig = create_multiline_eeg_plot(eeg_signals)
        st.plotly_chart(eeg_fig, use_container_width=True, key='eeg_multiline')
        
        st.markdown("---")
        
        # fNIRS multi-line plot
        fnirs_fig = create_multiline_fnirs_plot(fnirs_signals)
        st.plotly_chart(fnirs_fig, use_container_width=True, key='fnirs_multiline')
    
    # Increment refresh counter
    st.session_state.refresh_counter += 1
    
    # Auto-refresh after 60 seconds
    time.sleep(REFRESH_INTERVAL)
    st.rerun()


if __name__ == "__main__":
    main()