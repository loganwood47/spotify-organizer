from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from spotify_organizer.audio import Analyzer


def test_analyze_rejects_preview_shorter_than_one_patch():
    analyzer = Analyzer.__new__(Analyzer)  # Skip model loading.
    analyzer.es = SimpleNamespace(MonoLoader=lambda **_: lambda: np.zeros(16000, dtype=np.float32))
    analyzer.effnet = lambda audio: []  # What Essentia returns for audio shorter than ~3 s.
    with pytest.raises(RuntimeError, match="too short"):
        analyzer.analyze(Path("short.mp3"))
