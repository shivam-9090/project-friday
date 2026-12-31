from __future__ import annotations

import sys
from pathlib import Path

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import numpy as np
from friday.audio import nlms_filter


def test_aec_filter_reduces_echo():
    # Synthesize reference signal x (speaker output)
    np.random.seed(42)
    x = np.random.normal(0, 0.1, 8000).astype(np.float32)
    
    # Simulat echo path: a delayed and scaled version of x
    echo = 0.5 * np.roll(x, 10)
    
    # Synthesize desired signal d (echo + clean user speech)
    clean_speech = np.sin(2 * np.pi * 100 * np.arange(8000) / 16000).astype(np.float32) * 0.05
    d = echo + clean_speech
    
    # Run the filter
    e = nlms_filter(x, d, mu=0.5, h_len=64)
    
    # Compute RMS of initial input and filtered error
    initial_rms = np.sqrt(np.mean(d ** 2))
    filtered_rms = np.sqrt(np.mean(e ** 2))
    
    print(f"Initial RMS: {initial_rms:.6f} | Filtered RMS: {filtered_rms:.6f}")
    
    # The filtered error should have significantly less echo energy
    assert filtered_rms < initial_rms
