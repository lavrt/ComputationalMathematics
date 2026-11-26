"""Векторный метод Ньютона, адаптированный из system_iteration в lab3.ipynb."""

import numpy as np


class NewtonFailure(RuntimeError):
    def __init__(self, message, iterations):
        super().__init__(message)
        self.iterations = iterations


def newton(residual, jacobian, initial, *, atol=2e-12, rtol=5e-12, max_iter=20):
    """Вернуть корень и историю нормы невязки для принятых итераций."""
    z = np.array(initial, dtype=float, copy=True)
    value = residual(z)
    norm = np.max(np.abs(value))
    history = [norm]

    for iteration in range(max_iter + 1):
        tolerance = atol + rtol * max(1.0, np.max(np.abs(z)))
        if np.isfinite(norm) and norm <= tolerance:
            return z, history
        if iteration == max_iter or not np.isfinite(norm):
            break

        try:
            matrix = jacobian(z)
            step = np.linalg.solve(matrix, -value)
        except np.linalg.LinAlgError as exc:
            raise NewtonFailure("Вырожденный якобиан СНУ", iteration) from exc

        step_norm = np.max(np.abs(step))
        roundoff = 12 * np.finfo(float).eps * (np.abs(matrix) @ np.maximum(1.0, np.abs(z)))
        if step_norm <= tolerance and np.all(np.abs(value) <= tolerance + roundoff):
            return z, history

        # В жёсткой задаче сравниваем невязки в масштабе ньютоновской поправки.
        damping = 1.0
        for _ in range(12):
            trial = z + damping * step
            trial_value = residual(trial)
            trial_norm = np.max(np.abs(trial_value))
            if np.isfinite(trial_norm):
                correction = np.linalg.solve(matrix, -trial_value)
                if np.max(np.abs(correction)) < step_norm:
                    break
            damping *= 0.5
        else:
            raise NewtonFailure("Не удалось уменьшить невязку СНУ", iteration + 1)

        z, value, norm = trial, trial_value, trial_norm
        history.append(norm)

    raise NewtonFailure(f"Ньютон не сошёлся, невязка {norm:.2e}", iteration)
