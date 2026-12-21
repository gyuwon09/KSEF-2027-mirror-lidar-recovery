"""Pre-analysis: how sphere-fit error propagates to reflected-point recovery error.
Sensor at origin. Convex spherical mirror cap facing the sensor.
Assumed (not measured) parameters; for planning only."""
import numpy as np

rng = np.random.default_rng(0)

def kasa(P):
    A = np.c_[P, np.ones(len(P))]
    y = -(P**2).sum(1)
    p, *_ = np.linalg.lstsq(A, y, rcond=None)
    c = -p[:3] / 2
    r = np.sqrt(max(c @ c - p[3], 1e-12))
    return c, r

def geom(P, c, r, iters=30, R_known=None):
    # Gauss-Newton on orthogonal distance |P-c|-r
    for _ in range(iters):
        D = P - c
        dist = np.linalg.norm(D, axis=1)
        u = D / dist[:, None]
        if R_known is None:
            J = np.c_[-u, -np.ones(len(P))]
            res = dist - r
            dx, *_ = np.linalg.lstsq(J, -res, rcond=None)
            c = c + dx[:3]; r = r + dx[3]
        else:
            r = R_known
            res = dist - r
            dx, *_ = np.linalg.lstsq(-u, -res, rcond=None)
            c = c + dx
    return c, r

def ray_sphere_near(o, d, c, r):
    oc = o - c
    b = d @ oc
    disc = b * b - (oc @ oc - r * r)
    if disc < 0:
        return None
    return -b - np.sqrt(disc)

def trial(R, a, D, N, sigma, L, mode):
    C = np.array([D + R, 0.0, 0.0])           # mirror apex at x = D
    cosmax = np.sqrt(1 - (a / R) ** 2)
    # sample cap points uniformly in area
    z = rng.uniform(cosmax, 1.0, N)
    phi = rng.uniform(0, 2 * np.pi, N)
    s = np.sqrt(1 - z**2)
    n = np.c_[-z, s * np.cos(phi), s * np.sin(phi)]
    P = C + R * n
    u = P / np.linalg.norm(P, axis=1)[:, None]
    Pn = P + rng.normal(0, sigma, N)[:, None] * u   # range noise along beam
    c0, r0 = kasa(Pn)
    if mode == "kasa":
        c, r = c0, r0
    elif mode == "geom":
        c, r = geom(Pn, c0, r0)
    else:
        c, r = geom(Pn, c0, R, R_known=R)
    # test beam hitting the cap at half aperture
    Mt = C + R * np.array([-np.sqrt(1 - (0.5 * a / R) ** 2), 0.5 * a / R, 0.0])
    d = Mt / np.linalg.norm(Mt)
    t = np.linalg.norm(Mt)
    nt = (Mt - C) / R
    rt = d - 2 * (d @ nt) * nt
    Ptrue = Mt + L * rt
    rtot = t + L                                  # one-way path length the LiDAR reports
    th = ray_sphere_near(np.zeros(3), d, c, r)
    if th is None:
        return np.nan, np.nan, abs(r - R)
    Mh = th * d
    nh = (Mh - c) / r
    rh = d - 2 * (d @ nh) * nh
    Ph = Mh + (rtot - th) * rh
    ang = np.degrees(np.arccos(np.clip(nh @ nt, -1, 1)))
    return np.linalg.norm(Ph - Ptrue), ang, abs(r - R)

print("R[m] a[m] N  sigma[m] mode   |  radius err med | normal err med/95% [deg] | recovery err med/95% [m] (L=2m)")
for R in (1.0, 2.0):
    for N in (20, 100, 500):
        for sigma in (0.01, 0.03):
            for mode in ("kasa", "geom", "knownR"):
                out = np.array([trial(R, 0.3, 2.0, N, sigma, 2.0, mode) for _ in range(400)])
                out = out[~np.isnan(out[:, 0])]
                print(f"{R:.1f} 0.3 {N:4d} {sigma:.2f} {mode:6s} | {np.median(out[:,2]):.3f} | "
                      f"{np.median(out[:,1]):5.2f} / {np.percentile(out[:,1],95):5.2f} | "
                      f"{np.median(out[:,0]):.3f} / {np.percentile(out[:,0],95):.3f}")
