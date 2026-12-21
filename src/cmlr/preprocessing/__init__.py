"""1단계 — 전처리: 센서 관측값과 Dual Return의 가까운 귀환/먼 귀환 분류(설계서 §6.2)."""

from .returns import Observations, ReturnSplit, split_returns

__all__ = ["Observations", "ReturnSplit", "split_returns"]
