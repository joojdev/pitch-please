"""Testes rapidos: sinais sinteticos, sem baixar Demucs nem Whisper."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("PITCH_DATA", tempfile.mkdtemp(prefix="pitch-please-tests-"))

import engine as E  # noqa: E402


def voice(notes, start=0.0, total=None, amp=0.3):
    """'Voz' sintetica: harmonicos com envelope. notes = [(midi, segundos), ...]."""
    parts = []
    for midi, dur in notes:
        n = int(dur * E.SR)
        t = np.arange(n) / E.SR
        f = float(E.midi_to_hz(midi))
        y = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 9))
        fade = min(n // 4, int(0.01 * E.SR))
        env = np.ones(n)
        env[:fade] = np.linspace(0, 1, fade)
        env[-fade:] = np.linspace(1, 0, fade)
        parts.append(y * env)
    y = np.concatenate(parts) * amp / 1.8
    out = np.zeros(int((total or start + len(y) / E.SR) * E.SR), np.float32)
    a = int(start * E.SR)
    out[a:a + len(y)] = y[: len(out) - a]
    return out
