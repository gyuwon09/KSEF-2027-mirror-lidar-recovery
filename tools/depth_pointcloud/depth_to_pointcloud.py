"""Turn a monocular depth map + RGB photo into a coloured point cloud (PLY + offline HTML viewer).

The depth map is treated as *relative inverse depth* (bright = near), the usual output of
monocular depth networks (MiDaS / Depth Anything type). Its scale and shift are unknown, so
metric depth is NOT recoverable from the image alone. We map it with two assumed values
(가상 조건):

    d  = gray / 255                                  (0 = far, 1 = near)
    1/z = d * (1/z_near - 1/z_far) + 1/z_far          (z in metres, z_near..z_far)

Camera model (가상 조건): pinhole, principal point at the image centre, focal length from
an assumed 35 mm-equivalent focal length (default 26 mm, iPhone main camera class):
    f_px = (image diagonal in px / 2) / tan(diagonal FOV / 2),  diag FOV = 2 atan(43.27 / (2 f_35)).

Back-projection (OpenGL axes: x right, y up, camera looks along -z):
    X = (u - cx) z / f,   Y = -(v - cy) z / f,   Z = -z

Points across depth discontinuities ("flying pixels" between foreground and background) are
flagged with `edge = 1` when the 3x3 neighbourhood depth range exceeds `edge_rel` * z.
They are kept in the PLY (with the flag) and can be hidden in the viewer.

Run:
    python tools/depth_pointcloud/depth_to_pointcloud.py \
        --depth tools/depth_pointcloud/input/teddy_depth.jpg \
        --rgb   tools/depth_pointcloud/input/teddy_rgb.jpg
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter, minimum_filter

HERE = Path(__file__).resolve().parent
VENDOR = HERE.parent / "viewer" / "vendor"


def focal_from_35mm(width: int, height: int, f35: float) -> float:
    diag_fov = 2.0 * np.arctan(43.27 / (2.0 * f35))
    return 0.5 * np.hypot(width, height) / np.tan(diag_fov / 2.0)


def build_cloud(depth_gray: np.ndarray, rgb: np.ndarray, *, z_near: float, z_far: float,
                f35: float, stride: int, edge_rel: float, median: int, smooth: float):
    h, w = depth_gray.shape
    g = depth_gray.astype(np.float64)
    if median > 1:
        g = median_filter(g, size=median)  # suppress JPEG block noise in the depth map
    if smooth > 0:
        g = gaussian_filter(g, sigma=smooth)  # break up 8-bit quantisation steps (visible as stripes far away)
    d = g / 255.0
    inv_z = d * (1.0 / z_near - 1.0 / z_far) + 1.0 / z_far
    z = 1.0 / inv_z

    zmax_n = maximum_filter(z, size=3)
    zmin_n = minimum_filter(z, size=3)
    edge = (zmax_n - zmin_n) > edge_rel * z

    f = focal_from_35mm(w, h, f35)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    zs = z[v, u]
    X = (u - cx) * zs / f
    Y = -(v - cy) * zs / f
    Z = -zs
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    col = rgb[v, u].reshape(-1, 3).astype(np.uint8)
    flg = edge[v, u].reshape(-1).astype(np.uint8)
    meta = dict(width=w, height=h, stride=stride, focal_px=float(f), cx=cx, cy=cy,
                z_near=z_near, z_far=z_far, f35=f35, edge_rel=edge_rel, median=median, smooth=smooth,
                n_points=int(len(pts)), n_edge=int(flg.sum()))
    return pts, col, flg, meta


def write_ply(path: Path, pts: np.ndarray, col: np.ndarray, flg: np.ndarray) -> None:
    n = len(pts)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment monocular relative depth -> assumed metric (see depth_to_pointcloud.py)\n"
        "comment axes: x right, y up, camera looks along -z (OpenGL)\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar edge\nend_header\n"
    )
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("r", "u1"), ("g", "u1"), ("b", "u1"), ("e", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["r"], rec["g"], rec["b"] = col[:, 0], col[:, 1], col[:, 2]
    rec["e"] = flg
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(rec.tobytes())


def write_html(path: Path, pts, col, flg, meta, title: str) -> None:
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")
    html = (HERE / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*__THREE__*/", (VENDOR / "three.min.js").read_text(encoding="utf-8"))
    html = html.replace("/*__ORBIT__*/", (VENDOR / "OrbitControls.js").read_text(encoding="utf-8"))
    html = html.replace("__TITLE__", title)
    data = dict(meta=meta, pos=b64(pts), col=b64(col), edge=b64(flg))
    html = html.replace("/*__DATA__*/null", json.dumps(data))
    path.write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", required=True, type=Path)
    ap.add_argument("--rgb", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--name", default="teddy_pointcloud")
    ap.add_argument("--z-near", type=float, default=0.35, help="assumed depth of brightest pixel [m]")
    ap.add_argument("--z-far", type=float, default=2.5, help="assumed depth of darkest pixel [m]")
    ap.add_argument("--f35", type=float, default=26.0, help="assumed 35mm-equivalent focal length [mm]")
    ap.add_argument("--stride", type=int, default=2, help="pixel step (1 = every pixel)")
    ap.add_argument("--edge-rel", type=float, default=0.06, help="flying-pixel threshold (relative)")
    ap.add_argument("--median", type=int, default=3, help="median filter size on depth (1 = off)")
    ap.add_argument("--smooth", type=float, default=2.0, help="Gaussian sigma on depth [px] (0 = off)")
    a = ap.parse_args()

    depth = np.asarray(Image.open(a.depth).convert("L"))
    rgb = np.asarray(Image.open(a.rgb).convert("RGB"))
    if depth.shape != rgb.shape[:2]:
        depth = np.asarray(Image.open(a.depth).convert("L").resize(rgb.shape[1::-1], Image.BILINEAR))

    pts, col, flg, meta = build_cloud(depth, rgb, z_near=a.z_near, z_far=a.z_far, f35=a.f35,
                                      stride=a.stride, edge_rel=a.edge_rel, median=a.median,
                                      smooth=a.smooth)
    a.out.mkdir(parents=True, exist_ok=True)
    ply, html = a.out / f"{a.name}.ply", a.out / f"{a.name}.html"
    write_ply(ply, pts, col, flg)
    write_html(html, pts, col, flg, meta, title="깊이맵 → 포인트 클라우드")
    print(json.dumps(meta, indent=1))
    print(f"wrote {ply} ({ply.stat().st_size/1e6:.1f} MB)\nwrote {html} ({html.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
