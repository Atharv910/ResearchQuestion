"""
Recover the hidden push u(t) (and the start position and velocity) from noisy position readings.
Needs numerical_method.py (your 3-evaluation simulator) in the same folder.

Steps:  1 make fake readings   2 save the simulated paths
        3 choose the number of bumps: fewest bumps whose (unpenalized) fit gets the leftover down to
          the noise level (+10% slack), then multiply by a generosity factor
        4 set up the penalty   5 choose the penalty: try a list, keep the one whose leftover is closest to the noise level
        6 solve the equations  7 make the 95% band by repeating the whole fit on fake noise
"""
import math
import time

import numpy as np

from numerical_method import solve

t_start = time.time()

# ---------------- 1. your choices (change these) ----------------
OMEGA, BETA = 2 * math.pi, 0.5              # known constants
TRUE_X0, TRUE_V0 = 1.0, 2.0                 # hidden start values (only used to make the fake data)
TRUE_U = lambda t: 5 * math.sin(0.6 * t)    # hidden push (only used to make the fake data)
T_END, READ_DT = 10.0, .05                 # observation interval, time between readings
NOISE = 0.01                                # noise level (known)
SLACK = 0.10                                # accept a fit whose leftover is within 10% above the noise level
GENEROSITY = 1.25                           # final bumps = GENEROSITY x (fewest bumps that fit), rounded up
H = 1e-5                                    # simulator step size: error ~1e-13, far below the noise (0.01)
N_REPEATS = 500                             # fake runs used for the band (fig_repeats.png: 500 is where it settles)
rng = np.random.default_rng(0)

# ---------------- 2. fake readings, and the saved paths ----------------
t_read = np.arange(0, T_END + 1e-9, READ_DT)   # the reading times: 0, 0.05, 0.10, ..., 10.0
N = len(t_read)                                 # number of readings (201)


def saved_path(x0, v0, u=None):
    """Positions at the reading times for one simulator run."""
    t_out, x_out = solve(omega=OMEGA, beta=BETA, x0=x0, v0=v0, t_end=T_END,
                         h=H, dt_out=READ_DT, u=u)[:2]       # first two outputs: times, positions
    assert np.allclose(t_out[:N], t_read), "simulator's recording times don't match the reading times"
    return np.array(x_out[:N])                               # keep exactly the first N positions


clean = saved_path(TRUE_X0, TRUE_V0, TRUE_U)
y = clean + rng.normal(0, NOISE, N)         # the method only gets t_read and y

start_columns = [saved_path(1, 0), saved_path(0, 1)]   # start position 1, start velocity 1 (same for every k)


def bump_layout(k):
    """k bumps spread evenly from t=0 to t=T_END; width = spacing so neighbors overlap."""
    spacing = T_END / (k - 1)
    return np.arange(k) * spacing, spacing


def build_M(k):
    """One column per unknown: the 2 start paths + one simulated path per bump (height 1)."""
    centers, width = bump_layout(k)
    bump = lambda c: (lambda t: math.exp(-((t - c) / width) ** 2))
    return np.column_stack(start_columns + [saved_path(0, 0, bump(c)) for c in centers])


def rms(r):
    return np.sqrt(np.mean(r ** 2))


# ---------------- 3. choose the number of bumps ----------------
# A fit that has caught the push leaves only noise behind, so its leftover should be about the noise
# level. But even pure noise misses the noise level by ~5% (out of 201 readings), so we allow 10%
# (two of those wobbles). fig_slack.png shows 10% is a safe middle.
# Start at 2: the fewest bumps the layout allows (1 bump would mean spacing = T_END / 0).
k_min, fit_log = None, []
for k in range(2, 61):
    Mk = build_M(k)
    theta_k = np.linalg.lstsq(Mk, y, rcond=None)[0]           # plain least squares, no penalty
    left = rms(y - Mk @ theta_k)
    fit_log.append((k, left / NOISE))
    if left <= (1 + SLACK) * NOISE:
        k_min = k
        break
if k_min is None:
    raise RuntimeError("no bump count up to 60 reached the noise level: noise level wrong, or push too fast to resolve")
N_BUMPS = int(math.ceil(GENEROSITY * k_min))
centers, width = bump_layout(N_BUMPS)
M = Mk if N_BUMPS == k_min else build_M(N_BUMPS)               # N readings x (N_BUMPS + 2) unknowns

# ---------------- 4. the penalty: squared differences between neighboring heights ----------------
R = np.zeros((N_BUMPS - 1, N_BUMPS + 2))
for j in range(N_BUMPS - 1):
    R[j, 2 + j], R[j, 3 + j] = -1, 1


def fit(readings, lam):
    """Build the equations and solve them. Returns the unknowns and the matrix G."""
    G = M.T @ M + lam * R.T @ R              # numbers in front of the unknowns
    b = M.T @ readings                       # right-hand sides
    return np.linalg.solve(G, b), G


# ---------------- 5. choose the penalty: the one whose leftover is closest to the noise level ----------------
lams = 10.0 ** np.arange(-8, 2)              # penalties to try: 1e-8, 1e-7, ..., 10


def choose_lam(readings):
    gaps = []
    for lam in lams:
        theta, _ = fit(readings, lam)
        leftover = rms(readings - M @ theta)
        gaps.append(abs(leftover - NOISE))                    # how far the leftover is from the noise level
    return int(np.argmin(gaps))                               # position of the smallest gap


i_lam = choose_lam(y)
lam = lams[i_lam]

# ---------------- 6. final fit ----------------
theta, _ = fit(y, lam)
x0_hat, v0_hat, heights = theta[0], theta[1], theta[2:]
t_grid = np.linspace(0, T_END, 1001)
W = np.exp(-((t_grid[:, None] - centers[None, :]) / width) ** 2)   # bump values at each time
u_hat = W @ heights                                                # the recovered push
u_true = np.array([TRUE_U(t) for t in t_grid])

# ---------------- 7. the 95% band: repeat the WHOLE method on fake noisy readings ----------------
stand_in = M @ theta                         # readings the recovered push predicts
curves = []
for _ in range(N_REPEATS):
    fake_y = stand_in + rng.normal(0, NOISE, N)               # fresh noise
    th, _ = fit(fake_y, lams[choose_lam(fake_y)])             # same method, penalty chosen again
    curves.append(W @ th[2:])
low, high = np.percentile(curves, [2.5, 97.5], axis=0)        # middle 95% at each time

# ---------------- results ----------------
print("bump search (k, leftover/noise):  " + "  ".join(f"{k}:{l:.2f}" for k, l in fit_log))
print(f"fewest bumps that fit: {k_min}  ->  using {N_BUMPS} (x{GENEROSITY}, rounded up)")
print(f"chosen penalty: {lam:g}" + ("   WARNING: at edge of grid, widen it" if i_lam in (0, len(lams) - 1) else ""))
print(f"start position: {x0_hat:.4f} (true {TRUE_X0}),  start velocity: {v0_hat:.4f} (true {TRUE_V0})")
print(f"error in u(t) (RMS): {rms(u_hat - u_true):.3f}")
print(f"leftover / noise: {rms(y - M @ theta) / NOISE:.2f}")
print(f"true push inside the 95% band at {100 * np.mean((u_true >= low) & (u_true <= high)):.1f}% of times")
print(f"typical band half-width: {np.median((high - low) / 2):.3f}")
print(f"run time: {time.time() - t_start:.0f} s")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(9, 5))
    plt.fill_between(t_grid, low, high, color="#1D9E75", alpha=0.25, label="95% band")
    plt.plot(t_grid, u_true, "--", color="gray", lw=2, label="true push")
    plt.plot(t_grid, u_hat, color="#1D9E75", lw=2.5, label="recovered push")
    plt.xlabel("t"); plt.ylabel("u(t)"); plt.legend(); plt.tight_layout()
    plt.savefig("recovered_push.png", dpi=200)
except ImportError:
    pass
