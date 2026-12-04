"""
Numerical solver for   x'' = -omega^2 x - beta x' + u(t)
(u(t) is the external acceleration; leave it out for the unforced case u = 0)

Method: 3 acceleration evaluations per step, equally spaced
Default step size h = 5e-6.

One step of size h, from the known state (x, v) at the start of the step:
  Sample 1 (time offset 0):    rate of change at the start.
  Sample 2 (time offset h/2):  guess the state = start state moved h/2 along sample 1's rate,
                               then find the rate there.
  Sample 3 (time offset h):    guess the state = start state moved h along sample 2's rate,
                               then find the rate there.
  Update: move the whole step h along the average of the three rates.

"Rate" here means the pair (dx/dt, dv/dt) = (v, -omega^2 x - beta v + u(t)).
Each sample evaluates u at its own time: t, t + h/2 and t + h, where t is the start of the step.

Usage examples
  python numerical_method.py                                   # defaults below
  python numerical_method.py --omega "2*pi" --beta 0.5 --x0 1 --v0 2 --t_end 10
  python numerical_method.py --beta 0 --t_end 5 --compare --plot case_a.png
  python numerical_method.py --h 1e-3 --dt_out 0.01 --out run.csv
  python numerical_method.py --u "2*sin(4*pi*t)" --t_end 10                  # with a push u(t)
  python numerical_method.py --u "3*exp(-((t-5)/0.3)**2)"                    # a pulse near t = 5
  python numerical_method.py --u "0 if t < 5 else 2"                         # a sudden jump at t = 5
  (u is written as a formula in t; sin, cos, exp, sqrt, tanh, abs and pi are available.)

Or import it:
  from numerical_method import solve
  t, x, v = solve(omega=6.283185307, beta=0.5, x0=1, v0=2, t_end=10)
  t, x, v = solve(omega=6.283185307, beta=0.5, x0=1, v0=2, t_end=10, u=lambda t: 2*math.sin(t))
"""
import argparse
import cmath
import csv
import math
import time


# ----------------------------------------------------------------------------
# The method
# ----------------------------------------------------------------------------
def no_force(t):
    """u(t) = 0."""
    return 0.0


def rate(t, x, v, w2, beta, u):
    """(dx/dt, dv/dt) at time t from the equation of motion, including the push u(t)."""
    return v, -w2 * x - beta * v + u(t)


def step(t, x, v, h, w2, beta, u):
    """Advance (x, v) from time t to t + h using 3 evaluations."""
    # sample 1: start of the step (time t)
    r1x, r1v = rate(t, x, v, w2, beta, u)
    # sample 2: middle of the step (time t + h/2), state guessed using sample 1's rate
    r2x, r2v = rate(t + 0.5 * h, x + 0.5 * h * r1x, v + 0.5 * h * r1v, w2, beta, u)
    # sample 3: end of the step (time t + h), state guessed using sample 2's rate
    r3x, r3v = rate(t + h, x + h * r2x, v + h * r2v, w2, beta, u)
    # average of the three rates, applied over the whole step
    return (x + h * (r1x + r2x + r3x) / 3.0,
            v + h * (r1v + r2v + r3v) / 3.0)


def solve(omega, beta, x0, v0, t_end, t_start=0.0, h=5e-6, dt_out=0.001, u=None):
    """Integrate from t_start to t_end. Returns lists (t, x, v), saved about every dt_out.
    u is a function of time giving the external acceleration (default: no force)."""
    if h <= 0 or dt_out <= 0:
        raise ValueError("h and dt_out must be positive")
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start")
    if u is None:
        u = no_force
    w2 = omega * omega
    span = t_end - t_start
    n_full = int(span / h + 1e-9)                  # number of full steps
    last = span - n_full * h                       # leftover partial step (if any)
    save_every = max(1, round(dt_out / h))

    x, v = x0, v0
    ts, xs, vs = [t_start], [x0], [v0]
    for i in range(1, n_full + 1):
        x, v = step(t_start + (i - 1) * h, x, v, h, w2, beta, u)
        if i % save_every == 0:
            ts.append(t_start + i * h)
            xs.append(x)
            vs.append(v)
    if last > 1e-12 * span:                        # finish exactly at t_end
        x, v = step(t_start + n_full * h, x, v, last, w2, beta, u)
        ts.append(t_end)
        xs.append(x)
        vs.append(v)
    elif ts[-1] < t_end - 1e-12 * span:
        ts.append(t_end)
        xs.append(x)
        vs.append(v)
    return ts, xs, vs


# ----------------------------------------------------------------------------
# Exact solution (only for u = 0), used to check the numerical result
# ----------------------------------------------------------------------------
def exact(tau, omega, beta, x0, v0):
    """Exact x at time tau after the start, for x'' + beta x' + omega^2 x = 0."""
    disc = cmath.sqrt(beta ** 2 - 4 * omega ** 2)
    r1, r2 = (-beta + disc) / 2, (-beta - disc) / 2
    if abs(r1 - r2) < 1e-9:                        # critically damped
        r = r1.real
        return (x0 + (v0 - r * x0) * tau) * math.exp(r * tau)
    c2 = (v0 - r1 * x0) / (r2 - r1)
    c1 = x0 - c2
    return (c1 * cmath.exp(r1 * tau) + c2 * cmath.exp(r2 * tau)).real


# ----------------------------------------------------------------------------
# Command-line interface
# ----------------------------------------------------------------------------
def num(s):
    """Parse a number; allows simple expressions such as 2*pi."""
    return float(eval(s, {"__builtins__": {}}, {"pi": math.pi}))


FORCE_NAMES = {"pi": math.pi, "sin": math.sin, "cos": math.cos, "exp": math.exp,
               "sqrt": math.sqrt, "tanh": math.tanh, "abs": abs}


def parse_force(s):
    """Turn a formula in t, such as '2*sin(t)', into a function u(t)."""
    return eval("lambda t: " + s, {"__builtins__": {}, **FORCE_NAMES})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--omega", type=num, default=2 * math.pi, help="oscillator frequency (default 2*pi)")
    ap.add_argument("--beta", type=num, default=0.5, help="damping coefficient (default 0.5)")
    ap.add_argument("--x0", type=num, default=1.0, help="starting position (default 1)")
    ap.add_argument("--v0", type=num, default=2.0, help="starting velocity (default 2)")
    ap.add_argument("--t_start", type=num, default=0.0, help="start of the interval (default 0)")
    ap.add_argument("--t_end", type=num, default=10.0, help="end of the interval (default 10)")
    ap.add_argument("--h", type=num, default=5e-6, help="step size (default 5e-6)")
    ap.add_argument("--u", default=None, help='external acceleration as a formula in t, e.g. "2*sin(t)" (default: none)')
    ap.add_argument("--dt_out", type=num, default=0.001, help="save a point about every dt_out (default 0.001)")
    ap.add_argument("--out", default="solution.csv", help="CSV file to write")
    ap.add_argument("--compare", action="store_true", help="also compute the exact solution and the error")
    ap.add_argument("--plot", default=None, help="save a plot to this file (needs --compare for the exact curve)")
    a = ap.parse_args()

    n_steps = int((a.t_end - a.t_start) / a.h + 1e-9)
    print(f"omega={a.omega:.6g}  beta={a.beta:g}  x0={a.x0:g}  v0={a.v0:g}  "
          f"t=[{a.t_start:g}, {a.t_end:g}]  h={a.h:g}  ({n_steps:,} steps, "
          f"{3 * n_steps:,} evaluations)")
    u = parse_force(a.u) if a.u else None
    if a.u:
        print(f"external acceleration u(t) = {a.u}")
    t0 = time.perf_counter()
    ts, xs, vs = solve(a.omega, a.beta, a.x0, a.v0, a.t_end, a.t_start, a.h, a.dt_out, u)
    print(f"solved in {time.perf_counter() - t0:.2f} s, saved {len(ts):,} points")

    xe = None
    if a.compare and u is not None:
        print("note: --compare only works for u = 0 (no closed-form solution in general); "
              "see test_with_u.py for checks with a push")
    elif a.compare:
        xe = [exact(t - a.t_start, a.omega, a.beta, a.x0, a.v0) for t in ts]
        err = [abs(x - e) for x, e in zip(xs, xe)]
        print(f"max |numerical - exact| = {max(err):.2e}")

    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        uf = u if u is not None else no_force
        wr.writerow(["t", "x", "v", "u"] + (["x_exact", "abs_error"] if xe else []))
        for k, (t, x, v) in enumerate(zip(ts, xs, vs)):
            wr.writerow([t, x, v, uf(t)] + ([xe[k], abs(x - xe[k])] if xe else []))
    print(f"wrote {a.out}")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if xe:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                           gridspec_kw={"height_ratios": [3, 1.3]})
            ax1.plot(ts, xe, label="analytical", lw=2.5)
            ax1.plot(ts, xs, "--", label="numerical", lw=1.5)
            ax2.semilogy(ts, [max(e, 1e-17) for e in err], lw=1)
            ax2.set_ylabel("|error|")
            ax2.set_xlabel("t")
        else:
            fig, ax1 = plt.subplots(figsize=(9, 4.5))
            ax1.plot(ts, xs, label="numerical")
            ax1.set_xlabel("t")
        ax1.set_ylabel("x(t)")
        ax1.legend()
        ax1.set_title(f"omega={a.omega:.4g}, beta={a.beta:g}, x0={a.x0:g}, v0={a.v0:g}, h={a.h:g}")
        plt.tight_layout()
        plt.savefig(a.plot, dpi=200)
        print(f"saved {a.plot}")


if __name__ == "__main__":
    main()