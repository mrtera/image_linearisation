"""Numba replacements for remapping2D and remapping3D.

Copy this whole file's code, including the private helpers, in place of the
original two remapping functions. Existing calls keep their argument order.

FDML=False: centered monotonic half-period, from -pi/2 to +pi/2.
FDML=True:  centered quarter-period, from -pi/4 to +pi/4.

The input is intended to be uint16 intensity data, uniformly sampled in time.
The original factor-based linear upsampling convention is retained, including
uint16 interpolation and holding the final input row constant. factor may be
any positive integer. Exact inverse-sine boundaries replace the approximate
correction factors. Fractional overlaps of upsampled sample bins avoid empty
slices and independently rounded bin widths.

Output shape and uint16 dtype match the original functions. Final means are
rounded to the nearest integer, rather than truncated. Parallel workers own
separate output rows. No phase parameters are required.

Dependencies: numpy and numba. Leave flatten_4D as a separate function.
"""

import numpy as np
from numba import njit, prange


@njit
def _sine_sample_edges(n_in, n_out, FDML):
    edges = np.empty(n_out + 1, dtype=np.float64)
    edges[0] = 0.0
    edges[n_out] = float(n_in)
    for j in range(1, n_out):
        z = 2.0 * j / n_out - 1.0
        if FDML:
            u = 0.5 + (2.0 / np.pi) * np.arcsin(z / np.sqrt(2.0))
        else:
            u = 0.5 + np.arcsin(z) / np.pi
        edges[j] = min(float(n_in), max(0.0, n_in * u))
    return edges


@njit(parallel=True)
def _remap_sine_stack(data, n_out, factor, FDML):
    n_planes, n_rows, n_pixels = data.shape
    if n_planes < 1 or n_rows < 1 or n_pixels < 1 or n_out < 1:
        raise ValueError("Input dimensions and output row count must be positive")
    if factor < 1 or factor != int(factor):
        raise ValueError("factor must be a positive integer")
    factor = int(factor)
    n_up = n_rows * factor

    # Preserve the original interpolation and final-row holding convention.
    zoomed = np.empty((n_planes, n_up, n_pixels), dtype=np.uint16)
    for task in prange(n_planes * n_rows):
        plane = task // n_rows
        row = task % n_rows
        next_row = min(row + 1, n_rows - 1)
        for k in range(factor):
            alpha = k / factor
            for pixel in range(n_pixels):
                v0 = float(data[plane, row, pixel])
                v1 = float(data[plane, next_row, pixel])
                zoomed[plane, row * factor + k, pixel] = np.uint16(
                    v0 + alpha * (v1 - v0)
                )

    edges = _sine_sample_edges(n_up, n_out, FDML)
    for row in range(n_out):
        if edges[row + 1] <= edges[row]:
            raise ValueError("Output bins are too narrow for floating-point precision")

    output = np.empty((n_planes, n_out, n_pixels), dtype=np.uint16)
    for task in prange(n_planes * n_out):
        plane = task // n_out
        row = task % n_out
        left = edges[row]
        right = edges[row + 1]
        first = int(np.floor(left))
        stop = min(int(np.ceil(right)), n_up)
        width = right - left

        for pixel in range(n_pixels):
            total = 0.0
            for k in range(first, stop):
                weight = min(right, k + 1.0) - max(left, float(k))
                total += weight * float(zoomed[plane, k, pixel])
            value = np.rint(total / width)
            output[plane, row, pixel] = np.uint16(
                min(65535.0, max(0.0, value))
            )
    return output


@njit
def remapping3D(data, shape_array, factor, FDML=False):
    """Input [plane, row, pixel]; output row count is shape_array.shape[1]."""
    return _remap_sine_stack(data, shape_array.shape[1], factor, FDML)


@njit
def remapping2D(data, shape_array, factor, FDML=False):
    """Input [row, pixel]; output row count is shape_array.shape[0]."""
    return _remap_sine_stack(
        data[np.newaxis, :, :], shape_array.shape[0], factor, FDML
    )[0]
