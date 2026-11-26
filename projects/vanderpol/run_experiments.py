"""Рассчитать таблицы и графики проекта. Запуск: python run_experiments.py."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from integrators import (AB, METHODS, ORDERS, RADAU, RK, integrate_adaptive_bdf,
                         integrate_adaptive_radau, integrate_fixed, radau_stages)
from problems import Problem, lienard_coordinates, lienard_problem, vanderpol


PARAMETERS = (1000, 1_000_000)
FIXED_STEPS = (0.02, 0.005, 0.00125)
IMPLICIT = ("Radau3", "BDF2", "BDF3", "BDF3-N")
COLORS = {"ref": "#172741", "Radau3": "#167f92", "BDF2": "#be6838", "BDF3": "#8655ad"}
GRID_COLORS = ("#b7504b", "#be8b25", "#5b58a7", "#077e85")
FIGURES = ("trajectories.png", "phase.png", "steps.png", "fixed.png", "explicit.png")


def title_for(a):
    return rf"$a=10^{{{int(np.log10(a))}}}$"


def crossing(t, y):
    x = y[:, 0]
    indexes = np.flatnonzero((x[:-1] >= 0) != (x[1:] >= 0))
    return t[indexes] - x[indexes] * (t[indexes+1] - t[indexes]) / (x[indexes+1] - x[indexes])


def reference(problem, *, rtol):
    def event(t, y):
        return y[0]
    sol = solve_ivp(problem.rhs, problem.t_span, problem.y0, method="Radau",
                    jac=problem.jac, rtol=rtol, atol=rtol/50,
                    events=event, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


def compare_reference(first, second, a):
    checks = np.unique(np.concatenate((first.t, second.t)))
    error = first.sol(checks) - second.sol(checks)
    if len(first.t_events[0]) != len(second.t_events[0]):
        raise RuntimeError("Два контрольных расчёта дали разное число переходов")
    return {
        "delta_t_max": float(np.max(np.abs(first.t_events[0] - second.t_events[0]))),
        "delta_x_max": float(np.max(np.abs(error[0]))),
        "delta_v_over_a_max": float(np.max(np.abs(error[1])) / a),
    }


def summarize(a, method, h, s, ref):
    delta = s.y - ref.sol(s.t).T
    zeros = crossing(s.t, s.y)
    ref_zeros = ref.t_events[0]
    h_used = np.diff(s.t)

    return dict(a=a, method=method, h=h, status=s.status, t_end=float(s.t[-1]),
                steps=s.steps, rejected=s.rejected, solves=s.newton_solves,
                newton_iterations=s.newton_iterations, seconds=s.seconds,
                h_min=float(h_used.min()) if len(h_used) else None,
                h_max=float(h_used.max()) if len(h_used) else None,
                h_median=float(np.median(h_used)) if len(h_used) else None,
                error_x=float(np.max(np.abs(delta[:, 0]))),
                error_v_over_a=float(np.max(np.abs(delta[:, 1])) / a),
                transitions=len(zeros), first_zero=float(zeros[0]) if len(zeros) else None,
                first_zero_error=float(abs(zeros[0] - ref_zeros[0])) if len(zeros) else None,
                last_zero_error=float(abs(zeros[-1] - ref_zeros[-1]))
                    if s.status == "ok" and len(zeros) == len(ref_zeros) else None,
                peak_v_over_a=float(np.max(np.abs(s.y[:, 1])) / a),
                x_end=float(s.y[-1, 0]), v_end=float(s.y[-1, 1]), message=s.message)


def negative_axis_limits():
    # R(z) = 1 + z + ... + z^p/p! для выбранных явных РК.
    from math import factorial
    edges = {}
    for method in RK:
        p = ORDERS[method]
        def polynomial(r):
            return sum((-r)**k / factorial(k) for k in range(p+1))
        edges[method] = brentq(lambda r: abs(polynomial(r)) - 1, 0.1, 4.0)
    # Для многошагового уравнения на левой границе один корень равен -1.
    for method, coef in AB.items():
        alternating_sum = sum(c * (-1)**j for j, c in enumerate(coef))
        edges[method] = 2 / alternating_sum
    return edges


def explicit_experiments(a):
    problem = vanderpol(a, t_end=25/a)
    ref = reference(problem, rtol=2e-11)
    # Большой по модулю корень lambda^2 + 3*a*lambda + a = 0.
    fast = (3*a + np.sqrt(9*a*a - 4*a)) / 2
    rows, curves = [], {}
    for method, extent in negative_axis_limits().items():
        critical_h = extent / fast
        for factor in (0.8, 1.3):
            n = max(1, round(problem.t_span[1] / (factor * critical_h)))
            h = problem.t_span[1] / n
            s = integrate_fixed(problem, method, h, bound=50*a)
            y_ref = ref.sol(s.t)
            rows.append(dict(a=a, method=method, extent=extent, h_critical=critical_h,
                             h=h, h_over_critical=h/critical_h, regime=factor,
                             status=s.status, steps=s.steps, tau_end=float(a*s.t[-1]),
                             max_v_error=float(np.max(np.abs(s.y[:, 1] - y_ref[1]))),
                             v_final=float(s.y[-1, 1])))
            if method in ("RK4", "AB4"):
                curves[method, factor] = s
    return rows, curves, ref


def check_orders():
    # Три компоненты с разными масштабами и явной зависимостью от времени.
    k = np.array([-1.0, -0.5, 0.3])
    initial = np.array([1.0, 2.0, -0.5])
    def rhs(t, y):
        return k*y + np.sin(t)

    def exact(t):
        return np.exp(k*t) * (initial + 1/(1+k*k)) - (k*np.sin(t)+np.cos(t))/(1+k*k)

    problem = Problem(rhs, initial, (0.0, 2.0))   # Численный якобиан.
    rows = []
    for method in METHODS:
        previous = None
        for h in (0.2, 0.1, 0.05, 0.025):
            sol = integrate_fixed(problem, method, h)
            if sol.status != "ok":
                raise RuntimeError(f"Сбой на контрольной задаче: {method}")
            exact_values = exact(sol.t[:, None])
            error = float(np.max(np.abs(sol.y - exact_values)))
            slope = float(np.log2(previous/error)) if previous is not None else None
            rows.append(dict(method=method, order=ORDERS[method], h=h, error=error, slope=slope))
            previous = error
        if abs(rows[-1]["slope"] - ORDERS[method]) > 0.40:
            raise RuntimeError(f"Контроль наблюдаемого порядка не пройден: {method}")

    bdf = integrate_fixed(problem, "BDF3", 0.05)
    nordsieck = integrate_fixed(problem, "BDF3-N", 0.05)
    equivalent = float(np.max(np.abs(bdf.y - nordsieck.y)))
    if equivalent > 2e-10:
        raise RuntimeError("Формы BDF3 не совпали на контрольной задаче")
    return rows, equivalent


def check_stage():
    problem = vanderpol(1000)
    y_n, h = problem.y0, 2e-4
    y_stage, history = radau_stages(problem, 0.0, y_n, h)
    a, b, c = RADAU
    k = np.array([problem.rhs(t_i*h, y_i) for t_i, y_i in zip(c, y_stage)])
    consistency = np.max(np.abs(y_n + h*(b @ k) - y_stage[-1]))
    if consistency > 1e-10:
        raise RuntimeError("Не совпали две формулы y_(n+1) метода Radau")
    return dict(h=h, y_stage=y_stage.tolist(), k=k.tolist(), next_y=y_stage[-1].tolist(),
                residual=[float(v) for v in history], consistency=float(consistency))


def check_lienard(a, ref):
    problem = lienard_problem(a)
    matched = reference(problem, rtol=2e-11)
    if len(ref.t_events[0]) != len(matched.t_events[0]):
        raise RuntimeError("Две формы уравнения дали разное число переходов")
    test_t = np.unique(np.concatenate((matched.t, ref.t)))
    direct = lienard_coordinates(ref.sol(test_t).T, a)
    transformed = matched.sol(test_t).T
    return dict(max_x=float(np.max(np.abs(direct[:, 0]-transformed[:, 0]))),
                max_w_scaled=float(np.max(np.abs(direct[:, 1]-transformed[:, 1]))),
                max_crossing_shift=float(np.max(np.abs(ref.t_events[0]-matched.t_events[0]))))


def initialize_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12,
        "axes.labelcolor": "#253448", "text.color": "#253448",
        "axes.edgecolor": "#8293a4", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": "#415468", "ytick.color": "#415468", "axes.grid": True,
        "grid.color": "#d6e0ea", "grid.alpha": 0.75, "legend.frameon": False,
        "legend.fontsize": 9, "savefig.facecolor": "white",
    })


def save(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(folder, runs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), layout="constrained")
    for row, a in enumerate(PARAMETERS):
        ref, adaptive, _, _, _ = runs[a]
        precise = "Radau3 точный" if a == 1000 else "Radau3, r=1e-10"
        for col, name in enumerate((r"$y_1(t)$", r"$y_2(t)$")):
            ax = axes[row, col]
            ax.plot(ref.t, ref.y[col], color=COLORS["ref"], lw=1.05, label="Контроль SciPy")
            for method, key in (("BDF3", "BDF3"), ("Radau3", precise)):
                s = adaptive[key]
                ls = "--" if method == "Radau3" else ":"
                ax.plot(s.t, s.y[:, col], color=COLORS[method], lw=0.9, ls=ls, label=method)
            ax.set(title=f"{title_for(a)}  ·  {name}", xlabel=r"$t$", ylabel=name, xlim=(0, 20))
            if col == 1:
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    axes[0, 0].legend(loc="upper right", ncol=3)
    save(fig, folder / "trajectories.png")


def plot_phase(folder, runs):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.3), layout="constrained")
    for row, a in enumerate(PARAMETERS):
        ref, adaptive, _, _, _ = runs[a]
        precise = "Radau3 точный" if a == 1000 else "Radau3, r=1e-10"
        for col in (0, 1):
            ax = axes[row, col]
            datasets = [(ref.y.T, "Контроль SciPy", "ref", "-")]
            datasets.extend(
                (adaptive[key].y, name, name, linestyle)
                for key, name, linestyle in (
                    ("BDF3", "BDF3", ":"), (precise, "Radau3", "--"))
            )
            for points, label, color, ls in datasets:
                xy = lienard_coordinates(points, a) if col else points
                ax.plot(*xy.T, color=COLORS[color], lw=1.25, ls=ls, label=label)
            start = lienard_coordinates(ref.y[:, 0], a) if col else ref.y[:, 0]
            ax.scatter(*start, s=20, color="#be6838", zorder=4, label="Старт")
            coord = r"$w/a$" if col else r"$y_2$"
            ax.set(title=f"{title_for(a)}  ·  плоскость $(y_1, {coord[1:-1]})$",
                   xlabel=r"$y_1$", ylabel=coord)
            if not col:
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    axes[0, 1].legend(loc="lower right", ncol=2)
    save(fig, folder / "phase.png")


def plot_steps(folder, runs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), layout="constrained")
    tau = np.linspace(-18, 18, 600)
    for row, a in enumerate(PARAMETERS):
        ref, adaptive, _, _, _ = runs[a]
        zero = ref.t_events[0][0]
        ax_step, ax_fast = axes[row]
        ax_step.axvline(zero, color="0.45", lw=0.9, ls=":")
        ref_v = ref.sol(zero + tau/a)[1] / a
        ax_fast.plot(tau, ref_v, color=COLORS["ref"], lw=1.6, label="Контроль SciPy")
        variants = [
                ("Radau3", "Radau3", r"Radau3, $r=10^{-6}$", "--"),
                ("Radau3 точный", "ref", r"Radau3, $r=10^{-8}$", "-"),
                ("BDF3", "BDF3", r"BDF3, $r=10^{-6}$", ":"),
        ]
        if a == 1_000_000:
            variants.append(("Radau3, r=1e-10", "BDF2", r"Radau3, $r=10^{-10}$", "-."))
        for key, color, label, style in variants:
            sol = adaptive[key]
            sl = sol.t[1:] <= 1.10*zero
            ax_step.semilogy(sol.t[1:][sl], np.diff(sol.t)[sl],
                             color=COLORS[color], lw=1.1, ls=style, label=label)
            own_zero = crossing(sol.t, sol.y)[0]
            rescaled_t = a*(sol.t - own_zero)
            ax_fast.plot(rescaled_t, sol.y[:, 1]/a, color=COLORS[color],
                         lw=0.9, ls=style if key != "Radau3 точный" else "-.", label=label)
        ax_step.set(title=f"{title_for(a)}  ·  шаг до первого перехода", xlabel=r"$t$", ylabel=r"$h$")
        ax_fast.set(title=f"{title_for(a)}  ·  первый переход", xlim=(-18, 18),
                     xlabel=r"$a(t-t_*)$", ylabel=r"$y_2/a$")
    axes[1, 0].legend(loc="lower center")
    axes[1, 1].legend(loc="lower right")
    save(fig, folder / "steps.png")


def plot_fixed(folder, runs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), layout="constrained")
    for row, a in enumerate(PARAMETERS):
        ref, _, fixed, _, _ = runs[a]
        zero = ref.t_events[0][0]
        for col, method in enumerate(("Radau3", "BDF3")):
            ax = axes[row, col]
            left, right = zero - 0.14, zero + 0.065
            t_ref = np.r_[np.linspace(left, right, 900),
                          ref.t[(ref.t >= left) & (ref.t <= right)]]
            t_ref.sort()
            ax.plot(t_ref, ref.sol(t_ref)[0], color=COLORS["ref"], lw=1.4, label="Контроль SciPy")
            for i, (h, methods) in enumerate(fixed.items()):
                if method not in methods:
                    continue
                s = methods[method]
                color = GRID_COLORS[i]
                ax.plot(s.t, s.y[:, 0], color=color, lw=1, label=f"h = {h:g}")
                if s.status != "ok" and left <= s.t[-1] <= right:
                    ax.scatter(s.t[-1], s.y[-1, 0], marker="x", color=color, zorder=4)
            ax.set(title=f"{title_for(a)}  ·  {method}", xlim=(left, right), ylim=(-2.27, 1.59),
                   xlabel=r"$t$", ylabel=r"$y_1(t)$")
    axes[0, 0].legend(loc="lower left", ncol=2)
    save(fig, folder / "fixed.png")


def plot_explicit(folder, runs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), layout="constrained")
    tau = np.linspace(0, 25, 700)
    for row, a in enumerate(PARAMETERS):
        _, _, _, curves, ref = runs[a]
        for col, method in enumerate(("RK4", "AB4")):
            ax = axes[row, col]
            ax.plot(tau, ref.sol(tau/a)[1], color=COLORS["ref"], lw=1.3, label="Контроль SciPy")
            for factor, color, label in ((0.8, "#167f92", r"$h < h_{\rm кр}$"),
                                         (1.3, "#b7504b", r"$h > h_{\rm кр}$")):
                s = curves[method, factor]
                ax.plot(a*s.t, s.y[:, 1], color=color, marker=".", ms=2.3, lw=0.9, label=label)
            ax.set(title=f"{title_for(a)}  ·  {method}", xlim=(0, 25), ylim=(-2.4, 1.1),
                   xlabel=r"$\tau=at$", ylabel=r"$y_2(t)$")
    axes[0, 0].legend(loc="upper right")
    save(fig, folder / "explicit.png")


def write_table(folder, name, rows):
    with (folder / name).open("w", newline="", encoding="utf-8-sig") as file:
        out = csv.DictWriter(file, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def run(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").unlink(missing_ok=True)
    orders, equivalent = check_orders()
    summary = {"nordsieck_control_max_diff": equivalent, "stage_example": check_stage(), "cases": {}}
    fixed_rows, adaptive_rows, explicit_rows = [], [], []
    runs = {}

    for a in PARAMETERS:
        problem = vanderpol(a)
        print(f"a = {a:g} · контрольный расчёт", flush=True)
        ref = reference(problem, rtol=2e-11)
        ref_check = reference(problem, rtol=2e-10)
        case = {
            "first_zero": float(ref.t_events[0][0]),
            "last_zero": float(ref.t_events[0][-1]),
            "transitions": len(ref.t_events[0]), "x_end": float(ref.y[0, -1]),
            "v_end": float(ref.y[1, -1]), "peak_v_over_a": float(np.max(np.abs(ref.y[1])) / a),
            "reference_check": compare_reference(ref, ref_check, a),
            "lienard_check": check_lienard(a, ref),
        }
        summary["cases"][str(a)] = case

        print(f"a = {a:g} · равномерные сетки", flush=True)
        fixed = {}
        for h in FIXED_STEPS:
            fixed[h] = {}
            for method in METHODS:
                sol = integrate_fixed(problem, method, h, bound=50*a)
                fixed[h][method] = sol
                fixed_rows.append(summarize(a, method, h, sol, ref))

        if a == 1000:
            h = 0.0005
            fixed[h] = {}
            for method in ("RK4", *IMPLICIT):
                sol = integrate_fixed(problem, method, h, bound=50*a)
                fixed[h][method] = sol
                fixed_rows.append(summarize(a, method, h, sol, ref))
            first, second = fixed[h]["BDF3"], fixed[h]["BDF3-N"]
            n = min(len(first.t), len(second.t))
            case["nordsieck_common_end"] = float(first.t[n-1])
            case["nordsieck_max_diff"] = float(np.max(np.abs(first.y[:n] - second.y[:n])))

        print(f"a = {a:g} · адаптивные сетки", flush=True)
        adaptive = {}
        variants = [
                ("Radau3", "Radau3", 1e-6, 0.04),
                ("Radau3 точный", "Radau3", 1e-8, 0.01),
                ("BDF2", "BDF2", 1e-6, 0.04),
                ("BDF3", "BDF3", 1e-6, 0.04),
        ]
        if a == 1_000_000:
            variants.append(("Radau3, r=1e-10", "Radau3", 1e-10, 0.01))
        for label, method, rtol, h_max in variants:
            kwargs = dict(h_initial=0.08/a, h_max=h_max, rtol=rtol, atol=rtol/50)
            sol = (integrate_adaptive_radau(problem, **kwargs) if method == "Radau3"
                   else integrate_adaptive_bdf(problem, ORDERS[method], **kwargs))
            if sol.status != "ok" or sol.t[-1] != problem.t_span[1]:
                raise RuntimeError(f"Адаптивный интегратор {label} не дошёл до конца: {sol.message}")
            if len(crossing(sol.t, sol.y)) != case["transitions"]:
                raise RuntimeError(f"Число переходов {label} отличается от контрольного")
            adaptive[label] = sol
            adaptive_rows.append(dict(summarize(a, label, h_max, sol, ref), rtol=rtol))
        rows, curves, fast_ref = explicit_experiments(a)
        explicit_rows.extend(rows)
        runs[a] = ref, adaptive, fixed, curves, fast_ref

    initialize_style()
    plot_trajectories(folder, runs)
    plot_phase(folder, runs)
    plot_steps(folder, runs)
    plot_fixed(folder, runs)
    plot_explicit(folder, runs)
    for name, rows in (("fixed.csv", fixed_rows), ("adaptive.csv", adaptive_rows),
                       ("explicit.csv", explicit_rows), ("orders.csv", orders)):
        write_table(folder, name, rows)
    with (folder / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    print(f"Готово · {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    run(parser.parse_args().output)
