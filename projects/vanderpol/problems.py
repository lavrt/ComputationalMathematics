"""Правые части задач Коши и замена Льенара."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Problem:
    rhs: Callable
    y0: np.ndarray
    t_span: tuple[float, float]
    jac: Callable | None = None

    def jacobian(self, t, y):
        if self.jac is not None:
            return self.jac(t, y)
        spacing = np.cbrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(y))
        shifts = np.diag(spacing)
        return np.column_stack([
            (self.rhs(t, y + shift) - self.rhs(t, y - shift)) / (2 * h)
            for shift, h in zip(shifts, spacing)
        ])


def vanderpol(a, t_end=20.0):
    """Система (8.1) из практикума."""
    def rhs(t, y):
        x, v = y
        return np.array([v, -a * ((x * x - 1) * v + x)])

    def jac(t, y):
        x, v = y
        return np.array([[0.0, 1.0], [-a * (2 * x * v + 1), -a * (x * x - 1)]])

    return Problem(rhs, np.array([2.0, 0.0]), (0.0, t_end), jac)


def lienard_coordinates(y, a):
    """Последняя ось y содержит компоненты x, x'. Результат — координаты (x, w/a)."""
    x, v = np.moveaxis(np.asarray(y), -1, 0)
    return np.stack((x, v / a + x**3 / 3 - x), axis=-1)


def lienard_problem(a, t_end=20.0):
    def rhs(t, y):
        x, q = y
        return np.array([a * (q - x**3 / 3 + x), -x])

    def jac(t, y):
        x, _ = y
        return np.array([[-a * (x * x - 1), a], [-1.0, 0.0]])

    y0 = lienard_coordinates([2.0, 0.0], a)
    return Problem(rhs, y0, (0.0, t_end), jac)
