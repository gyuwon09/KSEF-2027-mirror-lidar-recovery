# 깊이맵 + 사진 → 포인트 클라우드

단안 깊이 추정 결과(흑백, 밝을수록 가까움)와 같은 크기의 RGB 사진을 합쳐 색이 입혀진 포인트 클라우드를 만든다. 결과는 PLY 파일(CloudCompare, MeshLab, Open3D에서 열 수 있음)과, 인터넷 없이 열리는 HTML 뷰어(three.js r147, `tools/viewer/vendor`를 재사용)이다.

```
python tools/depth_pointcloud/depth_to_pointcloud.py --depth tools/depth_pointcloud/input/teddy_depth.jpg --rgb tools/depth_pointcloud/input/teddy_rgb.jpg
```

→ `out/teddy_pointcloud.ply`, `out/teddy_pointcloud.html`

## 가상 조건 (깊이맵만으로는 정해지지 않는 값)
- 깊이맵은 **상대 역깊이**(disparity)로 보고 `1/z = d·(1/z_near − 1/z_far) + 1/z_far`로 바꾼다. 기본값 `--z-near 0.35 --z-far 2.5` [m]는 가정값이므로 절대 거리는 추정치다.
- 카메라: 핀홀 모델, 주점은 영상 중심, `--f35 26`(35 mm 환산 초점거리, 스마트폰 기본 카메라급)에서 f ≈ 769 px.
- 깊이 평활: 중앙값 3×3(JPEG 잡음 억제) + 가우시안 σ = 2 px(8비트 양자화 계단 완화). `--median 1 --smooth 0`이면 끈다.
- 경계 튐 점: 3×3 이웃 깊이 범위가 `--edge-rel`(0.06)·z보다 크면 `edge = 1`로 표시한다. PLY에는 남기고 뷰어에서 숨길 수 있다.

축: x 오른쪽, y 위, 카메라는 −z 방향을 본다(OpenGL).

## 뷰어 열기
```
python -m http.server 8766 --bind 127.0.0.1 --directory tools/depth_pointcloud/out
```
→ http://127.0.0.1:8766/teddy_pointcloud.html (`.claude/launch.json`의 `depth_pc`)
