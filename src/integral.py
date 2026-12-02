"""Imagen integral (Summed-Area Table) — sumas de rectángulos en O(1).

Referencia: Viola & Jones, CVPR 2001.
"""
from __future__ import annotations
import numpy as np


def compute(image: np.ndarray) -> np.ndarray:
    """Construye la imagen integral rellena de tamaño (H+1, W+1).

    La fila 0 y la columna 0 son ceros (padded SAT): permite acceder a
    cualquier esquina del rectángulo sin comprobar índices negativos.
    """
    # Array de ceros (H+1)×(W+1) — el relleno ocupa la fila/col 0
    ii = np.zeros((image.shape[0] + 1, image.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = image.astype(np.float64)
    # Dos acumulaciones consecutivas → tabla de área acumulada
    return ii.cumsum(axis=0).cumsum(axis=1)


def rect_sum(ii: np.ndarray, r: int, c: int, h: int, w: int) -> float:
    """Suma del rectángulo con esquina (r, c) y tamaño h×w.

    Fórmula de cuatro esquinas:  D - B - C + A
    """
    return float(ii[r + h, c + w] - ii[r, c + w] - ii[r + h, c] + ii[r, c])


def rect_sum_batch(
    ii: np.ndarray,
    r: np.ndarray, c: np.ndarray,
    h: np.ndarray, w: np.ndarray,
) -> np.ndarray:
    """Igual que rect_sum pero sobre arrays NumPy 1-D (sin bucles Python)."""
    return ii[r + h, c + w] - ii[r, c + w] - ii[r + h, c] + ii[r, c]
