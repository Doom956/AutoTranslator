"""What the voice separator reports about a stretch of speech."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Voice:
    lane: int
    audio: np.ndarray


@dataclass(frozen=True)
class Second:
    """A second person was heard."""
    change: int | None  # the sample where they took over, or None if both talk at once
