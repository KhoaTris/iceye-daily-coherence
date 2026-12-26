"""Line up two complex images and measure how similar their radar echoes are."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.fft import fft2, irfft2, rfft2


def _peak(surface: np.ndarray) -> tuple[float, float]:
    """Position of the maximum, refined with a parabola through its neighbours."""
    r, c = np.unravel_index(int(surface.argmax()), surface.shape)
    out = []
    for k, n, line in ((r, surface.shape[0], surface[:, c]), (c, surface.shape[1], surface[r])):
        a, b, d = line[(k - 1) % n], line[k], line[(k + 1) % n]
        bend = a - 2 * b + d
        out.append(k + (0.5 * (a - d) / bend if bend else 0.0))
    return tuple(p if p <= n / 2 else p - n for p, n in zip(out, surface.shape))


def offset(master: np.ndarray, other: np.ndarray) -> tuple[float, float, float]:
    """Shift (rows, cols) of ``other`` against ``master``, and the height of the match above noise."""
    a, b = np.abs(master), np.abs(other)
    a, b = np.log1p(a / (a.mean() + 1e-12)), np.log1p(b / (b.mean() + 1e-12))
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = rfft2((a - a.mean()) * window), rfft2((b - b.mean()) * window)
    surface = irfft2(np.conj(fa) * fb, a.shape)
    rows, cols = _peak(surface)
    return rows, cols, float((surface.max() - surface.mean()) / surface.std())


def flatten(cross: np.ndarray, block: int = 64) -> tuple[np.ndarray, list]:
    """Strongest fringe frequency (cycles per pixel, rows and cols) of overlapping blocks.

    A slope of the ground turns the phase steadily. Averaging over such fringes would make a steep
    but untouched mountain look changed, so every block is first turned back by its own frequency.
    """
    step = block // 2
    window = np.outer(np.hanning(block), np.hanning(block)).astype(np.float32)
    unit = cross / np.maximum(np.abs(cross), 1e-20)
    corners = [(r, c) for r in range(0, cross.shape[0] - block + 1, step)
               for c in range(0, cross.shape[1] - block + 1, step)]
    freq = np.zeros((len(corners), 2), np.float32)
    for start in range(0, len(corners), 512):
        part = corners[start : start + 512]
        stack = np.stack([unit[r : r + block, c : c + block] for r, c in part]) * window
        spectrum = np.abs(fft2(stack))
        freq[start : start + 512] = [_peak(s) for s in spectrum]
    return freq / block, corners


def coherence(master: np.ndarray, other: np.ndarray, window: tuple[int, int] = (9, 13), block: int = 64) -> np.ndarray:
    """0 = the surface changed completely, 1 = every echo is the same. Both images on one grid.

    The default window is about 19 x 19 m on the ground here.
    """
    size = window[::-1]
    cross = (master * np.conj(other)).astype(np.complex64)
    freq, corners = flatten(cross, block)
    weight = np.outer(np.hanning(block + 2)[1:-1], np.hanning(block + 2)[1:-1]).astype(np.float32)
    r, c = (np.mgrid[0:block, 0:block] - (block - 1) / 2).astype(np.float32)
    top, total = np.zeros(cross.shape, np.float32), np.full(cross.shape, 1e-20, np.float32)
    for (fr, fc), (i, j) in zip(freq, corners):
        view = np.s_[i : i + block, j : j + block]
        angle = np.float32(-2 * np.pi) * (fr * r + fc * c)
        cos, sin = cv2.polarToCart(np.ones_like(angle), angle)
        patch = cross[view]
        real = cv2.blur(patch.real * cos - patch.imag * sin, size)
        imag = cv2.blur(patch.real * sin + patch.imag * cos, size)
        top[view] += cv2.magnitude(real, imag) * weight
        total[view] += weight
    power = [cv2.blur((np.abs(v) ** 2).astype(np.float64), size) for v in (master, other)]
    return np.clip(top / total / np.sqrt(np.maximum(power[0] * power[1], 1e-30)), 0, 1).astype(np.float32)
