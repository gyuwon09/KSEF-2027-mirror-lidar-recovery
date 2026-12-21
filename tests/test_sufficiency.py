"""Stage 2: information-sufficiency indicators (design §6.5)."""

import numpy as np

from cmlr.estimation.sphere_fit import fit_sphere_ray
from cmlr.estimation.sufficiency import curvature_z, fit_plane_ray, normal_angle_std
from cmlr.geometry import normalize

S0 = np.array([5.0, 0.0, 0.0])


def patch(rng, n, half_angle_deg, R=1.0):
    u = rng.uniform(np.cos(np.radians(half_angle_deg)), 1.0, n)
    ph = rng.uniform(0.0, 2 * np.pi, n)
    v = np.c_[u, np.sqrt(1 - u * u) * np.cos(ph), np.sqrt(1 - u * u) * np.sin(ph)]
    M = R * v
    d = normalize(M - S0)
    return np.repeat(S0[None], n, 0), d, np.linalg.norm(M - S0, axis=1)


def test_plane_ray_fit_exact():
    rng = np.random.default_rng(0)
    n_true = normalize([1.0, 0.2, -0.1])
    d = normalize(rng.normal([-1, 0, 0], 0.1, (200, 3)))
    S = np.repeat(S0[None], 200, 0)
    c = 1.0
    t = (c - S @ n_true) / (d @ n_true)
    n, cc, ssr = fit_plane_ray(S, d, t)
    assert ssr < 1e-16
    assert abs(abs(n @ n_true) - 1) < 1e-10


def test_curvature_statistic_separates_sphere_from_plane():
    rng = np.random.default_rng(1)
    S, d, t = patch(rng, 400, 20.0)
    rho = t + rng.normal(0, 0.01, len(t))
    fit = fit_sphere_ray(S, d, rho, (np.zeros(3), 1.0))
    z_sphere, s = curvature_z(S, d, rho, fit)
    assert abs(s - 0.01) < 0.002 and z_sphere > 10
    # a plane measured with the same noise: z is O(1)
    n = np.array([1.0, 0.0, 0.0])
    tp = (1.0 - S @ n) / (d @ n)
    zs = []
    for _ in range(40):
        rp = tp + rng.normal(0, 0.01, len(tp))
        f = fit_sphere_ray(S, d, rp, (np.array([-50.0, 0, 0]), 51.0))
        zs.append(curvature_z(S, d, rp, f)[0])
    assert np.median(zs) < 2.0


def test_normal_angle_std_matches_monte_carlo():
    """The covariance-propagated normal-angle std agrees with the empirical spread."""
    rng = np.random.default_rng(2)
    S, d, t = patch(rng, 300, 15.0)
    probe_S, probe_d, _ = patch(np.random.default_rng(99), 5, 10.0)
    pred, emp = [], []
    for _ in range(150):
        rho = t + rng.normal(0, 0.01, len(t))
        fit = fit_sphere_ray(S, d, rho, (np.zeros(3), 1.0))
        pred.append(normal_angle_std(probe_S, probe_d, fit))
        oc = probe_S - fit.center
        B = np.sum(probe_d * oc, 1)
        t1 = -B - np.sqrt(B * B - np.sum(oc * oc, 1) + fit.radius ** 2)
        M = probe_S + t1[:, None] * probe_d
        emp.append((M - fit.center) / fit.radius)
    emp = np.array(emp)
    ang_sd = np.sqrt(np.sum(emp.var(axis=0), axis=1))  # spread of the normal vector per probe beam
    ratio = np.median(np.array(pred), axis=0) / ang_sd
    assert np.all((ratio > 0.8) & (ratio < 1.25)), ratio
