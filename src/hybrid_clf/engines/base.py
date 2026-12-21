"""Engine interface."""
from __future__ import annotations

from typing import Protocol

from ..schemas import Prediction


class Engine(Protocol):
    name: str

    def predict(self, text: str) -> Prediction: ...
