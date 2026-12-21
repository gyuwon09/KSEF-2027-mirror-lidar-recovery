"""3단계 — 거울 검출: 거울이 어디에서 반사하는지, 그리고 정말 거울인지를 판단한다.

rim.py              테두리 틀로부터 반사 영역 추정(§6.9)
discrimination.py   직접 관측 일치도로 거울과 투과 면을 판별(§6.8)
"""

from .discrimination import Discrimination, DiscriminationParams, discriminate
from .rim import RegionEstimate, RegionParams, estimate_region

__all__ = ["Discrimination", "DiscriminationParams", "discriminate",
           "RegionEstimate", "RegionParams", "estimate_region"]
