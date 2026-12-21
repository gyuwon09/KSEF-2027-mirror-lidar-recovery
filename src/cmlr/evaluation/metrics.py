"""설계서 §8.3의 평가 지표."""

from __future__ import annotations

import numpy as np

from ..correction import PointClass


def _rmse(err: np.ndarray) -> float:
    """오차 크기 배열의 RMSE. 빈 배열이면 NaN."""
    return float(np.sqrt(np.mean(err**2))) if err.size else float("nan")


def recovery_metrics(measured: np.ndarray, restored: np.ndarray, truth: np.ndarray,
                     pred_cls: np.ndarray, gt_ghost: np.ndarray, valid: np.ndarray,
                     held: np.ndarray | None = None, success_radius: float = 0.05) -> dict:
    """하나의 대응점 집합에 대한 검출·복원 지표를 계산한다.

    인자:
        measured / restored / truth: (N, 3) 귀환마다의 위치 P′, P, P_true [m].
        pred_cls: 귀환마다의 PointClass. gt_ghost: 정답 반사 오류점 여부.
        valid: 실제로 존재하는 귀환(측정 거리가 유한). held: 보류된 귀환.
        success_radius: "정확히 복원"으로 볼 기준 거리 [m] (미리 정한 5 cm).
    반환:
        지표 이름을 키로 하는 dict. RMSE_before와 RMSE_after는 같은 집합(모든 실제 반사
        오류점)에서 계산한다. 복원하지 못한 반사 오류점은 측정점 그대로 RMSE_after에 들어간다.
    """
    # 검출: 반사 오류점으로 분류한 것과 정답 반사 오류점의 일치
    pred_ghost = (pred_cls == PointClass.GHOST) & valid
    gt = gt_ghost & valid
    normal = ~gt_ghost & valid  # 정상점(반사 오류점이 아닌 귀환)
    tp = int(np.sum(pred_ghost & gt))
    fp = int(np.sum(pred_ghost & ~gt))
    fn = int(np.sum(~pred_ghost & gt))

    # 복원: 실제 반사 오류점마다 보정 전후의 정답까지 거리 [m]
    err_before = np.linalg.norm(measured[gt] - truth[gt], axis=1)
    err_after = np.linalg.norm(restored[gt] - truth[gt], axis=1)
    moved = np.linalg.norm(restored - measured, axis=1) > 1e-9  # 출력이 측정점과 달라진 귀환
    rb, ra = _rmse(err_before), _rmse(err_after)
    return {
        "n_returns": int(valid.sum()),
        "n_true_ghost": int(gt.sum()),
        "TP": tp, "FP": fp, "FN": fn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "RMSE_before": rb,
        "RMSE_after": ra,
        "eta_percent": (1.0 - ra / rb) * 100.0 if rb > 0 else float("nan"),  # 오차 감소율 η
        "err_after_median": float(np.median(err_after)) if err_after.size else float("nan"),
        "err_after_p95": float(np.percentile(err_after, 95)) if err_after.size else float("nan"),
        "err_after_max": float(np.max(err_after)) if err_after.size else float("nan"),
        # S_recovery: 기준 거리 이내로 복원된 실제 반사 오류점의 비율
        "S_recovery_percent": float(np.mean(err_after <= success_radius) * 100.0) if err_after.size else float("nan"),
        "success_radius_m": success_radius,
        # 보류율: 실제 반사 오류점 가운데 보류된 비율
        "hold_rate_percent": float(np.mean(held[gt]) * 100.0) if held is not None and gt.any() else 0.0,
        # 정상점 오이동률: 정상점을 잘못 옮긴 비율
        "normal_moved_percent": float(np.mean(moved[normal]) * 100.0) if normal.any() else 0.0,
    }
