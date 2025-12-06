"""
IRIS - Interactive Real-time Insight System
Multimodal AI Scene Narrator for Accessible Video Understanding
"""

__version__ = "0.1.0"
__author__ = "IRIS Team"

from iris.modules import vision, audio, emotion, fusion, narration, qa

__all__ = [
    "vision",
    "audio",
    "emotion",
    "fusion",
    "narration",
    "qa"
]
