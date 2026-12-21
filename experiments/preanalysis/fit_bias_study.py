"""Bias study (M2 review): orthogonal-distance fit (ODR) vs ray-constrained range-residual MLE.

(1) Cause: ODR on a single-view 10° patch, σ = 2 cm, with noise along the beam / along the
    normal / isotropic.  (2) ODR vs MLE on the range residual rho - t1(C, R; S, d), which uses
    the known beam origin S and direction d.  (3) Three views 0/±20°.
Seed 0. Run: PYTHONIOENCODING=utf-8 python experiments/preanalysis/fit_bias_study.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments" / "e0_reference_reproduction"))
import numpy as np
from scipy.optimize import least_squares
import run_e0 as E
from cmlr.estimation.sphere_fit import fit_sphere_geometric, fit_sphere_linear

def ray_t1(S, d, C, R):
    oc = S - C; B = 2*np.sum(d*oc, 1); K = np.sum(oc*oc, 1) - R*R; disc = B*B - 4*K
    t = (-B - np.sqrt(np.maximum(disc, 0)))/2
    return t, np.sqrt(np.maximum(-disc, 0))/2       # penalty term for misses (continuous at disc=0)

def fit_ray(S, d, rho, init):
    def res(p):
        t, miss = ray_t1(S, d, p[:3], p[3]); return rho - t + miss
    sol = least_squares(res, np.r_[init[0], init[1]], method="lm", xtol=1e-12, ftol=1e-12)
    return sol.x[:3], abs(sol.x[3])

def make(rng, n, sigma, views=(0.0,), mode="beam"):
    Ss, ds, rhos, Xs = [], [], [], []
    for phi in views:
        S = E.sensor_position(phi); M = E.sample_cap(rng, n, 0.425, S, 10.0)
        d = (M - S)/np.linalg.norm(M - S, axis=1, keepdims=True); t = np.linalg.norm(M - S, axis=1)
        eps = rng.normal(0, sigma, n)
        if mode == "beam":   X = M + eps[:, None]*d
        elif mode == "normal": X = M + eps[:, None]*(M - E.CENTER)/E.R_TRUE
        else:                X = M + rng.normal(0, sigma, (n, 3))  # isotropic, σ per axis
        Ss.append(np.repeat(S[None], n, 0)); ds.append(d); rhos.append(t + eps); Xs.append(X)
    return np.concatenate(Ss), np.concatenate(ds), np.concatenate(rhos), np.concatenate(Xs)

def study(label, n, sigma, views=(0.0,), mode="beam", reps=60, seed=0, ray=True):
    rng = np.random.default_rng(seed); Ro, Rr = [], []
    for _ in range(reps):
        S, d, rho, X = make(rng, n, sigma, views, mode)
        f = fit_sphere_geometric(X); Ro.append(f.radius)
        if ray: Rr.append(fit_ray(S, d, rho, (f.center, f.radius))[1])
    Ro = np.array(Ro); out = f"{label:38s} ODR R̂ mean {Ro.mean():.3f} (|e| med {np.median(abs(Ro-1))*100:5.1f}%)"
    if ray:
        Rr = np.array(Rr); out += f" | RAY R̂ mean {Rr.mean():.3f} sd {Rr.std():.3f} (|e| med {np.median(abs(Rr-1))*100:5.1f}%)"
    print(out, flush=True)

print("== (1) cause: noise direction, ODR only, single view, σ=2 cm, N=5000")
for mode in ("beam", "normal", "iso"):
    study(f"noise {mode}", 5000, 0.02, mode=mode, reps=20, ray=False)
print("== (2) ODR vs ray-residual MLE, single view")
for sigma in (0.005, 0.02):
    for n in (200, 1800, 20000):
        study(f"σ={sigma*100:g}cm N={n}", n, sigma, reps=60 if n < 20000 else 15)
print("== (3) three views 0/±20°, 200 per view")
for sigma in (0.005, 0.02):
    study(f"σ={sigma*100:g}cm 3 views N=600", 200, sigma, views=(0.0, 20.0, -20.0))
