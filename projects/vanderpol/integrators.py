"""Явные и неявные интеграторы систем ОДУ на равномерной и адаптивной сетках."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from nonlinear import NewtonFailure, newton
from problems import Problem


def tableau(a, b):
    a = np.array(a, dtype=float)
    return a, np.array(b, dtype=float), a.sum(axis=1)


RK = {
    "RK1": tableau([[0]], [1]),
    "RK2": tableau([[0, 0], [1/2, 0]], [0, 1]),
    "RK3": tableau([[0, 0, 0], [1/2, 0, 0], [-1, 2, 0]], [1/6, 2/3, 1/6]),
    "RK4": tableau([[0, 0, 0, 0], [1/2, 0, 0, 0],
                    [0, 1/2, 0, 0], [0, 0, 1, 0]], [1/6, 1/3, 1/3, 1/6]),
}
AB = {
    "AB1": np.array([1.0]),
    "AB2": np.array([3, -1]) / 2,
    "AB3": np.array([23, -16, 5]) / 12,
    "AB4": np.array([55, -59, 37, -9]) / 24,
}
RADAU = tableau([[5/12, -1/12], [3/4, 1/4]], [3/4, 1/4])
BDF = {
    "BDF2": (3/2, np.array([2, -1/2])),
    "BDF3": (11/6, np.array([3, -3/2, 1/3])),
}
NORDSIECK = "BDF3-N"
PASCAL3 = np.array([[1, 1, 1, 1], [0, 1, 2, 3], [0, 0, 1, 3], [0, 0, 0, 1]])
CORRECTION3 = np.array([1, 11/6, 1, 1/6])
METHODS = (*RK, *AB, "Radau3", *BDF, NORDSIECK)
ORDERS = {name: int(name[2:]) for name in (*RK, *AB)}
ORDERS.update({"Radau3": 3, "BDF2": 2, "BDF3": 3, NORDSIECK: 3})


@dataclass
class Solution:
    t: np.ndarray
    y: np.ndarray
    status: str
    steps: int
    newton_solves: int
    newton_iterations: int
    rejected: int
    seconds: float
    message: str = ""


def rk_step(rhs, t, y, h, coefficients):
    a, b, c = coefficients
    stages = np.empty((len(b), y.size))
    for i, c_i in enumerate(c):
        stages[i] = rhs(t + c_i * h, y + h * (a[i, :i] @ stages[:i]))
    return y + h * (b @ stages)


def radau_stages(problem, t, y, h):
    """Решить совместную СНУ в переменных Y_i = y_n + h sum_j a_ij K_j."""
    a, _, c = RADAU
    size = y.size
    identity = np.eye(size)
    times = t + c * h

    def residual(flat_stages):
        stages = flat_stages.reshape(2, size)
        slopes = np.array([problem.rhs(t_i, point) for t_i, point in zip(times, stages)])
        return (stages - y - h * (a @ slopes)).ravel()

    def jacobian(flat_stages):
        stages = flat_stages.reshape(2, size)
        j_first, j_second = [
            problem.jacobian(t_i, point) for t_i, point in zip(times, stages)
        ]
        return np.block([
            [identity - h * a[0, 0] * j_first, -h * a[0, 1] * j_second],
            [-h * a[1, 0] * j_first, identity - h * a[1, 1] * j_second],
        ])

    root, history = newton(residual, jacobian, np.tile(y, 2))
    return root.reshape(2, size), history


def radau_step(problem, t, y, h):
    stages, history = radau_stages(problem, t, y, h)
    # Последняя строка A равна b, поэтому y_{n+1} = Y_2.
    return stages[-1], len(history) - 1


def bdf_root(problem, t, base, factor, guess):
    identity = np.eye(guess.size)

    def residual(y):
        return y - base - factor * problem.rhs(t, y)

    def jacobian(y):
        return identity - factor * problem.jacobian(t, y)

    root, history = newton(residual, jacobian, guess)
    return root, len(history) - 1


def integrate_fixed(problem: Problem, method: str, h: float, *, bound=np.inf):
    """Решить задачу с постоянным h. При сбое вернуть рассчитанный префикс."""
    if method not in METHODS:
        raise ValueError(f"Неизвестный метод: {method}")
    t0, end = problem.t_span
    if not np.isfinite(h) or h <= 0 or end <= t0:
        raise ValueError("Требуются положительные шаг и длина интервала")
    duration = end - t0
    n_steps = round(duration / h)
    if n_steps < 1 or not np.isclose(n_steps * h, duration, rtol=1e-12, atol=1e-14):
        raise ValueError("Длина интервала должна быть кратна шагу h")

    points = np.linspace(t0, end, n_steps + 1)
    values = np.empty((n_steps + 1, len(problem.y0)))
    values[0] = problem.y0
    if method in AB:
        order = len(AB[method])
        slopes = [problem.rhs(t0, values[0])]
    if method in BDF:
        alpha, beta = BDF[method]
    z = None
    solves, iterations, completed = 0, 0, 0
    status, message = "ok", ""
    start = perf_counter()

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for n, t in enumerate(points[:-1]):
            y = values[n]
            try:
                if method in RK:
                    next_y = rk_step(problem.rhs, t, y, h, RK[method])
                elif method in AB:
                    if n < order - 1:
                        next_y = rk_step(problem.rhs, t, y, h, RK[f"RK{order}"])
                    else:
                        next_y = y + h * (AB[method] @ np.stack(slopes[::-1]))
                else:
                    solves += 1
                    if method == "Radau3" or n < ORDERS[method] - 1:
                        next_y, count = radau_step(problem, t, y, h)
                    elif method == NORDSIECK:
                        if z is None:
                            y0, y1, y2 = values[:3]
                            z = np.stack((y2, (3*y2 - 4*y1 + y0)/2,
                                          (y2 - 2*y1 + y0)/2, np.zeros_like(y2)))
                        predicted = PASCAL3 @ z
                        gamma = CORRECTION3[1]
                        base = predicted[0] - predicted[1] / gamma
                        next_y, count = bdf_root(problem, points[n+1], base, h/gamma, y)
                        z = predicted + CORRECTION3[:, None] * (next_y - predicted[0])
                        z[0] = next_y
                    else:
                        prior = values[n-len(beta)+1:n+1][::-1]
                        base = (beta @ prior) / alpha
                        next_y, count = bdf_root(problem, points[n+1], base, h/alpha, y)
                    iterations += count
            except NewtonFailure as error:
                iterations += error.iterations
                status, message = "newton", str(error)
                break

            if not np.all(np.isfinite(next_y)) or np.max(np.abs(next_y)) > bound:
                status, message = "diverged", "Превышен предел нормы или получено inf/nan"
                break
            values[n+1] = next_y
            completed = n + 1
            if method in AB:
                slopes.append(problem.rhs(points[n+1], next_y))
                if len(slopes) > order:
                    slopes.pop(0)

    return Solution(points[:completed+1], values[:completed+1], status, completed,
                    solves, iterations, 0, perf_counter() - start, message)


def integrate_adaptive_radau(problem: Problem, *, h_initial=1e-3, h_max=0.1,
                             rtol=1e-7, atol=1e-9):
    """Radau IIA(3), сравнение одного полного и двух половинных шагов."""
    t0, end = problem.t_span
    if end <= t0 or min(h_initial, h_max, rtol, atol) <= 0:
        raise ValueError("Нужны положительные шаги, допуски и длина интервала")
    points, values = [t0], [problem.y0.copy()]
    h = min(h_initial, h_max)
    min_h = 32 * np.finfo(float).eps * max(1.0, abs(t0), abs(end))
    solves, iterations, rejected = 0, 0, 0
    status, message = "ok", ""
    start = perf_counter()

    def advance(t, y, step):
        nonlocal solves, iterations
        solves += 1
        try:
            result, count = radau_step(problem, t, y, step)
        except NewtonFailure as error:
            iterations += error.iterations
            raise
        iterations += count
        return result

    while points[-1] < end:
        t, y = points[-1], values[-1]
        remaining = end - t
        h = min(h, remaining)
        if h < min_h and h < remaining:
            status, message = "step", "Шаг уменьшился до предела машинной точности"
            break
        try:
            coarse = advance(t, y, h)
            half = advance(t, y, h/2)
            fine = advance(t + h/2, half, h/2)
        except NewtonFailure:
            rejected += 1
            h *= 0.5
            continue

        scale = atol + rtol * np.maximum(np.abs(y), np.abs(fine))
        error = np.max(np.abs(fine - coarse) / (7 * scale))
        if error <= 1:
            points.append(end if h == remaining else t + h)
            values.append(fine)
        else:
            rejected += 1

        factor = 0.9 * max(error, 1e-16)**(-1/4)
        h = min(h_max, h * np.clip(factor, 0.2, 4.0))

    return Solution(np.array(points), np.array(values), status, len(points)-1,
                    solves, iterations, rejected, perf_counter() - start, message)


def integrate_adaptive_bdf(problem: Problem, order: int, *, h_initial=1e-3,
                           h_max=0.1, rtol=1e-7, atol=1e-9):
    """Метод Гира с переменным шагом и оценкой по разности с экстраполяцией."""
    t0, end = problem.t_span
    if order not in (2, 3):
        raise ValueError("Поддерживаются порядки 2 и 3")
    if end <= t0 or min(h_initial, h_max, rtol, atol) <= 0:
        raise ValueError("Нужны положительные шаги, допуски и длина интервала")

    points, values = [t0], [problem.y0.copy()]
    h = min(h_initial, h_max)
    min_h = 32 * np.finfo(float).eps * max(1.0, abs(t0), abs(end))
    solves, iterations, rejected = 0, 0, 0
    status, message = "ok", ""
    start = perf_counter()

    def advance(stepper, *args):
        nonlocal solves, iterations
        solves += 1
        try:
            result, count = stepper(problem, *args)
        except NewtonFailure as error:
            iterations += error.iterations
            raise
        iterations += count
        return result

    while points[-1] < end:
        t, y = points[-1], values[-1]
        remaining = end - t
        h = min(h, remaining)
        if h < min_h and h < remaining:
            status, message = "step", "Шаг уменьшился до предела машинной точности"
            break
        next_time = end if h == remaining else t + h

        try:
            if len(points) <= order:
                coarse = advance(radau_step, t, y, h)
                half = advance(radau_step, t, y, h/2)
                next_y = advance(radau_step, t + h/2, half, h/2)
                estimate = (next_y - coarse) / 7
                error_power = 1/4
            else:
                past_times = np.asarray(points[-order-1:][::-1])
                past_values = np.asarray(values[-order-1:][::-1])
                offsets = (past_times - next_time) / h
                powers = np.arange(order + 1)[:, None]
                moments = np.zeros(order + 1)
                moments[1] = 1
                derivative_weights = np.linalg.solve(
                    np.r_[0.0, offsets[:order]] ** powers, moments)
                alpha = derivative_weights[0]
                base = (-derivative_weights[1:] @ past_values[:order]) / alpha
                moments[0], moments[1] = 1, 0
                extrapolation = np.linalg.solve(offsets ** powers, moments)
                predicted = extrapolation @ past_values
                next_y = advance(bdf_root, next_time, base, h/alpha, y)
                estimate = next_y - predicted
                error_power = 1/(order + 1)
        except NewtonFailure:
            rejected += 1
            h *= 0.5
            continue

        scale = atol + rtol * np.maximum(np.abs(y), np.abs(next_y))
        error = np.max(np.abs(estimate) / scale)
        if error <= 1:
            points.append(next_time)
            values.append(next_y)
        else:
            rejected += 1

        factor = 0.9 * max(error, 1e-16)**(-error_power)
        h = min(h_max, h * np.clip(factor, 0.2, 1.5))

    return Solution(np.array(points), np.array(values), status, len(points)-1,
                    solves, iterations, rejected, perf_counter() - start, message)
