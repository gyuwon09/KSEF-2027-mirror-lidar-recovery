"""전체 방법: Dual Return 프레임에서 보정된 점까지(설계서 §6).

    1단계  preprocessing   Dual Return 분리                          cmlr.preprocessing
    2단계  estimation      구면 추정과 정보 충분성                   cmlr.estimation
    3단계  detection       반사 영역 추정과 거울 판별                cmlr.detection
    4단계  correction      3분류와 복원                              cmlr.correction

구면 추정이 정보 충분성 규칙을 통과할 때까지 시점을 하나씩 더한다(조건부 다중 시점,
설계서 §6.6). 그 뒤 판정 연쇄는 다음 상태 중 하나로 끝난다.

    구면을 전혀 찾지 못함             NO_SPHERE     아무것도 바꾸지 않음
    규칙을 끝내 만족하지 못함         INSUFFICIENT  구면 근처 빔을 보류
    곡률이 유의하지 않음              NOT_CURVED    구면 근처 빔을 보류
    테두리를 확인하지 못함(§6.9)      NO_RIM        구면 근처 빔을 보류
    판정할 먼 귀환이 너무 적음        UNDECIDED     구면 근처 빔을 보류
    판별 결과 거울이 아님             REJECTED      아무것도 바꾸지 않음(§6.8)
    그 밖의 경우                      RESTORED      대상 시점의 반사 오류점을 복원

보정 대상은 첫 번째 시점이다. 임계값: 정보 충분성 규칙은 E3(기준 설정용 데이터)에서 정했고,
곡률 검정은 z >= 5이다(z^2는 구면 대 평면의 우도비 통계량이다. 평면은 구면 모형의 경계
R → ∞라서 "평면이면 자유도 1의 카이제곱"이라는 표준 근사가 엄밀히 성립하지 않으므로, 5는
데이터로 조정하지 않고 미리 정한 보수적 기준이다. 설계서 §6.13). 테두리 여백은
E4-A(기준 설정용 데이터)에서 정했고, 판별 비율의 임계값은 1이다(조정하지 않음).

곡률 검정을 두는 이유: 거의 평면인 추정(R이 수백 m)은 예측 오차가 작아서 정보 충분성 규칙을
통과할 수 있다. 또 수직 평면에 대한 반사는 바닥을 바닥으로 옮기므로, 판별로는 평판 유리와
평판 거울을 구별할 수 없다(검정을 추가하기 전 E4의 평판 유리 90회 중 3회). 평면 반사체는 연구
범위(볼록거울) 밖이므로, 곡률이 유의하지 않은 면은 보류한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .correction import SphereModel, ray_sphere_front, recover_sphere
from .detection import (Discrimination, DiscriminationParams, RegionEstimate, RegionParams, discriminate,
                        estimate_region)
from .estimation import PipelineParams, SphereEstimate, SufficiencyReport, SufficiencyThresholds, assess, estimate_sphere
from .preprocessing import Observations

# E3(기준 설정용 데이터)에서 채택한 규칙. e_pred_max의 전체 정밀도 값은
# experiments/e3_multiview/results/e3_summary.json에 있다(문서에는 4.67 cm로 반올림해 적음).
E3_RULE = SufficiencyThresholds(n_min=20, e_pred_max=0.04666653826348639)


class Status:
    """판정 연쇄의 최종 상태(모듈 설명의 표 참고). 값은 결과 파일에 그대로 기록되는 문자열이다."""

    NO_SPHERE = "no_sphere"
    INSUFFICIENT = "insufficient"
    NOT_CURVED = "not_curved"
    NO_RIM = "no_rim"
    UNDECIDED = "undecided"
    REJECTED = "rejected"
    RESTORED = "restored"


@dataclass(frozen=True)
class SystemParams:
    """전체 방법의 매개변수 묶음.

    pipeline: 구면 추정과 3분류의 매개변수(eps_s, eps_r, tau 등).
    rule: 정보 충분성 규칙(기본값은 E3에서 채택한 규칙).
    region: 테두리 추정 매개변수. disc: 광학적 판별 매개변수.
    z_curved: 곡률 유의성 기준 z(이 값 미만이면 NOT_CURVED로 보류).
    """

    pipeline: PipelineParams = field(default_factory=PipelineParams)
    rule: SufficiencyThresholds = E3_RULE
    region: RegionParams = field(default_factory=RegionParams)
    disc: DiscriminationParams = field(default_factory=DiscriminationParams)
    z_curved: float = 5.0

    def as_dict(self) -> dict:
        """결과 기록용으로 모든 매개변수를 중첩 dict로 반환한다."""
        return {"pipeline": self.pipeline.as_dict(), "rule": self.rule.as_dict(),
                "region": self.region.as_dict(), "disc": self.disc.as_dict(), "z_curved": self.z_curved}


@dataclass
class SystemResult:
    """:func:`process` 의 결과. 배열의 첫 축 2는 (가까운 귀환, 먼 귀환), N은 대상 시점의 빔 수이다."""

    status: str
    k_used: int  # 사용한 시점 수
    indicators: dict | None = None  # 사용한 추정의 SufficiencyReport(정보 충분성 지표)
    sphere: tuple | None = None  # 제안 방법(빔 거리 잔차) 추정의 (C, R)
    region: RegionEstimate | None = None
    disc: Discrimination | None = None
    cls: np.ndarray | None = None  # (2, N) 대상 시점의 PointClass
    point: np.ndarray | None = None  # (2, N, 3) 대상 시점의 출력 위치 [m]
    held: np.ndarray | None = None  # (2, N) 보류로 표시된 귀환


# ----- 대상 시점의 출력 -------------------------------------------------------------------------
def _unchanged(target: Observations):
    """측정점을 그대로 반환한다. 분류하지 않고(-1) 보류도 하지 않는다."""
    pts = target.S[None] + target.rho[..., None] * target.d[None]  # (2, N, 3) P′ = S + ρd
    return np.full(target.rho.shape, -1), pts, np.zeros(target.rho.shape, bool)


def _held_near_sphere(target: Observations, C, R, surface_points: np.ndarray, w_max: float):
    """표면점 집합 근처에서 추정 구면과 만나는 빔의 귀환을 옮기지 않고 보류로만 표시한다.

    범위는 테두리 탐색의 관심 영역(표면점 평균 방향에서 각도 2 arcsin(w_max/R) 이내)이다.
    구 전체를 보류하면, 추정이 거의 평면일 때(R이 수십 m) 스캔 대부분이 보류된다.
    """
    # 구 중심에서 본 표면점들의 평균 방향 a(단위벡터)
    a = (surface_points - C).mean(axis=0)
    a /= np.linalg.norm(a)
    # 관심 영역의 반각 [rad]: 반폭 w_max인 거울이 차지하는 각도의 2배, 최대 90°
    theta = min(np.pi / 2, 2.0 * np.arcsin(min(1.0, w_max / R)))
    t1, M, n = ray_sphere_front(target.S, target.d, C, R)
    front = np.isfinite(t1) & (np.sum(target.d * n, axis=1) < 0)  # 앞쪽 반사면에 닿는 빔(d·n < 0)
    with np.errstate(invalid="ignore"):
        roi = front & ((M - C) / R @ a >= np.cos(theta))
    cls, pts, _ = _unchanged(target)
    return cls, pts, roi[None] & np.isfinite(target.rho)


def _restored(target: Observations, model: SphereModel, eps_r: float):
    """확인된 거울 모델로 대상 시점의 가까운 귀환과 먼 귀환을 각각 분류·복원한다."""
    cls, pts, held = [], [], []
    for k in range(2):  # k = 0: 가까운 귀환, 1: 먼 귀환
        r = recover_sphere(target.S, target.d, target.rho[k], model, eps_r)
        cls.append(r.cls)
        pts.append(r.point)
        held.append(r.held)
    return np.array(cls), np.array(pts), np.array(held)


# ----- 조건부 다중 시점을 포함한 2단계 ----------------------------------------------------------
@dataclass
class _ViewSearch:
    """조건부 시점 추가 탐색의 결과."""

    k_used: int
    accepted: bool
    estimate: SphereEstimate | None  # 이후 단계에 쓰는 추정(None: 어떤 시점 조합에서도 구면 없음)
    report: SufficiencyReport | None
    obs: Observations | None
    last_report: SufficiencyReport | None  # 마지막으로 시도한 시점 조합의 평가


def _estimate_with_conditional_views(frames_by_view: list, params: SystemParams, seed: int) -> _ViewSearch:
    """시점 1..k(k = 1, 2, ...)로 추정하고, 처음으로 규칙을 통과한 추정에서 멈춘다.

    끝까지 통과하지 못하면 구면을 만든 마지막 시점 조합의 결과를 반환한다(설계서 §6.6).
    """
    est = rep = obs = None
    k_used = 0
    last_sphere = None
    for k in range(1, len(frames_by_view) + 1):
        # 앞의 k개 시점의 프레임을 모두 합쳐 하나의 관측 집합으로 만든다
        frames = [f for v in range(k) for f in frames_by_view[v]]
        views = [v for v in range(k) for _ in frames_by_view[v]]
        obs = Observations.from_frames(frames, views=views)
        est = estimate_sphere(obs, params.pipeline, np.random.default_rng([seed, k, 7]))
        rep = assess(obs, est, params.pipeline.eps_s, params.pipeline.tau)
        k_used = k
        # "ray" = 빔 거리 잔차 MLE(제안 방법, 설계서 §6.7 3단계)의 추정
        if est.ok and est.fits.get("ray") is not None:
            last_sphere = (est, rep, obs)
        if est.ok and params.rule.accepts(rep):
            break
    if last_sphere is None:
        return _ViewSearch(k_used, False, None, None, None, rep)
    accepted = est.ok and est.fits.get("ray") is not None and params.rule.accepts(rep)
    if accepted:
        return _ViewSearch(k_used, True, est, rep, obs, rep)
    return _ViewSearch(k_used, False, *last_sphere, rep)


# ----- 공개 진입점 -----------------------------------------------------------------------------
def process(frames_by_view: list, params: SystemParams = SystemParams(), seed: int = 0) -> SystemResult:
    """전체 방법을 실행한다.

    인자:
        frames_by_view: 시점마다 Dual Return 프레임 리스트 하나(센서 자세는 알려져 있음).
            첫 번째 시점이 점을 보정할 대상 시점이다.
        seed: RANSAC 난수 시드(같은 입력이면 같은 결과).
    반환:
        판정 연쇄의 상태와 대상 시점의 출력 점을 담은 :class:`SystemResult`.
    """
    target = Observations.from_frames(frames_by_view[0])

    # 2단계: 정보 충분성을 통과할 때까지 시점을 더하며 구면 추정
    search = _estimate_with_conditional_views(frames_by_view, params, seed)
    k = search.k_used
    if search.estimate is None:
        ind = search.last_report.as_dict() if search.last_report else None
        return SystemResult(Status.NO_SPHERE, k, ind, None, None, None, *_unchanged(target))

    est, rep, obs = search.estimate, search.report, search.obs
    fit = est.fits["ray"]
    C, R = fit.center, fit.radius
    ind = rep.as_dict()
    # 표면점 G: 각 빔의 가장 가까운 귀환 위치 중 표면점 집합에 속한 빔만
    G = obs.points(np.nanmin(np.where(np.isfinite(obs.rho), obs.rho, np.inf), axis=0))[est.surface_beams]
    # 아래에서 반사 영역을 확인하지 못하고 끝날 때 쓸 보류 결과를 미리 만들어 둔다
    held = _held_near_sphere(target, C, R, G, params.region.w_max)  # 반사 영역 미확인 시 보류(§6.13)

    if not search.accepted:
        return SystemResult(Status.INSUFFICIENT, k, ind, (C, R), None, None, *held)
    # 곡률 유의성 검정: z가 NaN이거나 기준 미만이면 평면에 가까운 면으로 보고 보류
    if not (np.isfinite(rep.z_curv) and rep.z_curv >= params.z_curved):
        return SystemResult(Status.NOT_CURVED, k, ind, (C, R), None, None, *held)

    # 3단계: 반사 영역(테두리)을 추정한 뒤, 거울인지 판별
    region = estimate_region(obs, C, R, est.surface_beams, params.region, np.random.default_rng([seed, 11]))
    if not region.ok:
        return SystemResult(Status.NO_RIM, k, ind, (C, R), region, None, *held)
    model = SphereModel(C, R, region.axis, region.alpha)
    disc = discriminate(target, model, params.pipeline.eps_r, params.disc)
    if not disc.decided:
        return SystemResult(Status.UNDECIDED, k, ind, (C, R), region, disc, *held)
    if not disc.is_mirror:
        # 거울이 아니면(예: 투명 덮개) 보류하지 않고 측정점을 그대로 둔다
        return SystemResult(Status.REJECTED, k, ind, (C, R), region, disc, *_unchanged(target))

    # 4단계: 대상 시점의 3분류와 복원
    return SystemResult(Status.RESTORED, k, ind, (C, R), region, disc,
                        *_restored(target, model, params.pipeline.eps_r))


__all__ = ["E3_RULE", "Status", "SystemParams", "SystemResult", "process"]
