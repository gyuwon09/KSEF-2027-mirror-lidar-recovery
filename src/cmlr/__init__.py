"""cmlr — Convex Mirror LiDAR Recovery (볼록거울 LiDAR 반사 오류점 복원).

Dual Return LiDAR로 구면 볼록거울을 검출하고, 반사 오류점(Ghost Point) P′를 실제 물체 위치 P로
복원하는 방법과, 이를 평가하는 데 쓰는 시뮬레이터를 담는다. 절 번호("설계서 §6.7")는
docs/research_design.md를 가리킨다.

방법 (처리 순서)
    cmlr.preprocessing   1단계  관측 정리, Dual Return 분리
    cmlr.estimation      2단계  구면 추정, 정보 충분성 평가
    cmlr.detection       3단계  반사 영역(테두리) 추정, 거울 판별
    cmlr.correction      4단계  3분류, 하우스홀더 반사로 복원
    cmlr.pipeline        조건부 다중 시점과 판정 연쇄를 포함한 전체 단계

시뮬레이션과 평가
    cmlr.sensor          Ouster OS1-32 Rev6 빔 기하
    cmlr.scene           장면 구성 요소와 실험 장면
    cmlr.sim             광선 추적과 Dual Return 모델(L1–L3)
    cmlr.evaluation      정답 대비 평가 지표
    cmlr.geometry        공용 벡터 함수(반사, 하우스홀더, 회전)

빠른 시작
    >>> from cmlr.pipeline import process
    >>> result = process(frames_by_view)        # cmlr.sim의 프레임, 시점마다 리스트 하나
    >>> result.status, result.point             # "restored", 시점 0의 보정된 점
"""

__version__ = "0.2.0"
