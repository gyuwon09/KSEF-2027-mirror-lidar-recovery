"""E5-빔폭 보조 실험: Shadow Boxing 실험 배치(거울 1.1 m, 곰 인형)에서 빔 폭(L3)의 영향.

`run_beam.py`와 처리·난수열·평가가 모두 같고, 장면만 `cmlr.scene.presets.sb_scene`으로 바꾼다.
목적: 거울을 센서 가까이 두는 Shadow Boxing 조건에서 빔 폭 효과가 무시할 만큼 작아지는지 확인한다.

Run:  python experiments/e5_beam_width/run_beam_sb.py [--workers 20] [--seeds 5]
      → results/beam_runs_sb.json, 요약은 analyse 없이 아래 --summary 로 출력
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_beam as RB  # noqa: E402
from cmlr.scene.presets import SB_GEOMETRY, sb_scene  # noqa: E402

# 장면 교체: run_beam.one_run 은 e1_scene(radius=R, **E3.SCENES[SCENE]) 로 장면을 만든다.
# 모듈 최상위에서 바꾸므로 Windows(spawn) 작업 프로세스에도 똑같이 적용된다.
RB.E3.SCENES["sb"] = SB_GEOMETRY
RB.SCENE = "sb"
RB.e1_scene = sb_scene

if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", str(RB.OUT / "beam_runs_sb.json")]
    RB.main()
