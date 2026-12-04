from collections.abc import Sequence
from typing import Generic, TypeVar

import attrs
import networkx as nx
import numpy as np
from numba import njit
from numpy.ma import MaskedArray

TNumber = TypeVar("TNumber", bound=np.number)

_UNMATCHED = -1
_NDIM_2D = 2


@attrs.frozen(kw_only=True)
class Cycles(Generic[TNumber]):
    """Cycles of the eigenvalues."""

    cycles: list[np.ndarray[tuple[int, int], np.dtype[TNumber]]]
    """Cycles of the eigenvalues of length num_cycles.

    Ordered by length in descending order of shape (cycle_length, num_points)."""
    graph: nx.DiGraph
    """Graph of the cycles. If eigvals[i, -1] ~ eigvals[j, 0], then
    there is an edge from i to j."""
    eigvals: np.ndarray[tuple[int, int], np.dtype[TNumber]]
    """Continuous eigenvalues of shape (num_complete_eigenvalues, num_points)."""
    incomplete_eigvals: MaskedArray[tuple[int, int], np.dtype[TNumber]]
    """Continuous eigenvalues of shape (num_eigenvalues, num_points)
    with some NaN values."""

    @property
    def connected_cycles(self) -> list[np.ndarray[tuple[int], np.dtype[TNumber]]]:
        """
        List of connected sequences of eigenvalues of length num_cycles.

        Prdered by length in descending order same as self.cycles
        of shape (cycle_length, num_points).
        """
        return [
            np.stack(
                [np.concatenate(np.roll(cycle, -i, axis=0)) for i in range(cycle.shape[0])],
                axis=0,
            )
            for cycle in self.cycles
        ]

    @property
    def cycle_lengths(self) -> list[int]:
        """Lengths of the cycles in descending order, same as self.cycles."""
        return [cycle.shape[0] for cycle in self.cycles]

    @property
    def max_cycle_length(self) -> int:
        """Maximum length of the cycles."""
        if len(self.cycle_lengths) == 0:
            return 0
        return max(self.cycle_lengths)


@njit(cache=True)
def _row_min_init(
    xi: TNumber,
    y: np.ndarray[tuple[int], np.dtype[TNumber]],
) -> tuple[int, float]:
    xr = np.float64(xi.real)
    xim = np.float64(xi.imag)
    bj = 0
    dr = xr - np.float64(y[0].real)
    di = xim - np.float64(y[0].imag)
    bd = dr * dr + di * di
    for j in range(1, y.shape[0]):
        dr = xr - np.float64(y[j].real)
        di = xim - np.float64(y[j].imag)
        d = dr * dr + di * di
        if d < bd:
            bd = d
            bj = j
    return bj, bd


@njit(cache=True)
def _row_min_masked(
    xi: TNumber,
    y: np.ndarray[tuple[int], np.dtype[TNumber]],
    col_used: np.ndarray[tuple[int], np.dtype[np.bool_]],
    first_col: int,
) -> tuple[int, float]:
    xr = np.float64(xi.real)
    xim = np.float64(xi.imag)
    bj = first_col
    dr = xr - np.float64(y[first_col].real)
    di = xim - np.float64(y[first_col].imag)
    bd = dr * dr + di * di
    if not (bd <= 0.0):
        for j in range(first_col + 1, y.shape[0]):
            if not col_used[j]:
                dr = xr - np.float64(y[j].real)
                di = xim - np.float64(y[j].imag)
                d = dr * dr + di * di
                if d < bd:
                    bd = d
                    bj = j
                    if bd <= 0.0:
                        break
    return bj, bd


@njit(cache=True)
def _select_best_row(
    row_used: np.ndarray[tuple[int], np.dtype[np.bool_]],
    best_d: np.ndarray[tuple[int], np.dtype[np.float64]],
) -> int:
    best_i = _UNMATCHED
    min_d = np.inf
    for i in range(row_used.shape[0]):
        if not row_used[i] and (best_i == _UNMATCHED or best_d[i] < min_d):
            min_d = best_d[i]
            best_i = i
    return best_i


@njit(cache=True)
def _update_rows(
    x: np.ndarray[tuple[int], np.dtype[TNumber]],
    row_used: np.ndarray[tuple[int], np.dtype[np.bool_]],
    y: np.ndarray[tuple[int], np.dtype[TNumber]],
    col_used: np.ndarray[tuple[int], np.dtype[np.bool_]],
    best_j: np.ndarray[tuple[int], np.dtype[np.intp]],
    best_d: np.ndarray[tuple[int], np.dtype[np.float64]],
    chosen_j: int,
    first_col: int,
) -> None:
    for i in range(x.shape[0]):
        if not row_used[i] and best_j[i] == chosen_j:
            bj, bd = _row_min_masked(x[i], y, col_used, first_col)
            best_j[i] = bj
            best_d[i] = bd


@njit(cache=True)
def _argmatch_core(
    x: np.ndarray[tuple[int], np.dtype[TNumber]],
    x_mask: np.ndarray[tuple[int], np.dtype[np.bool_]],
    y: np.ndarray[tuple[int], np.dtype[TNumber]],
) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.intp]],
    np.ndarray[tuple[int], np.dtype[np.bool_]],
    int,
]:
    n = x.shape[0]
    m = y.shape[0]
    result = np.full(n, _UNMATCHED, dtype=np.intp)
    col_used = np.zeros(m, dtype=np.bool_)
    if n == 0 or m == 0:
        return result, col_used, 0

    row_used = x_mask.copy()
    best_j = np.full(n, _UNMATCHED, dtype=np.intp)
    best_d = np.empty(n, dtype=np.float64)
    n_active = 0
    for i in range(n):
        if not x_mask[i]:
            n_active += 1
            best_j[i], best_d[i] = _row_min_init(x[i], y)

    first_col = 0
    for _ in range(min(n_active, m)):
        best_i = _select_best_row(row_used, best_d)
        chosen_j = best_j[best_i]
        result[best_i] = chosen_j
        row_used[best_i] = True
        col_used[chosen_j] = True

        while first_col < m and col_used[first_col]:
            first_col += 1
        if first_col == m:
            break

        _update_rows(x, row_used, y, col_used, best_j, best_d, chosen_j, first_col)
    return result, col_used, n_active


@njit(cache=True)
def argmatch_from_closest(
    x: np.ndarray[tuple[int], np.dtype[TNumber]],
    y: np.ndarray[tuple[int], np.dtype[TNumber]],
    /,
) -> np.ndarray[tuple[int], np.dtype[np.intp]]:
    """
    Match the elements of x and y from the closest without duplicates.

    Parameters
    ----------
    x : np.ndarray[tuple[int], np.dtype[TNumber]]
        First array of shape (n,).
    y : np.ndarray[tuple[int], np.dtype[TNumber]]
        Second array of shape (m,).

    Returns
    -------
    np.ndarray[tuple[int], np.dtype[np.intp]]
        Array of shape (n,) with matched indices into ``y``, or ``-1`` if unmatched.
        When ``result[i] >= 0``, ``(x[i], y[result[i]])`` is the matched pair.

    """
    if x.ndim != 1:
        raise ValueError("x.ndim should be 1")
    if y.ndim != 1:
        raise ValueError("y.ndim should be 1")
    x_mask = np.zeros(x.shape[0], dtype=np.bool_)
    result, _, _ = _argmatch_core(x, x_mask, y)
    return result


@njit(cache=True)
def argmatch_from_closest_masked(
    x: np.ndarray[tuple[int], np.dtype[TNumber]],
    x_mask: np.ndarray[tuple[int], np.dtype[np.bool_]],
    y: np.ndarray[tuple[int], np.dtype[TNumber]],
    /,
) -> np.ndarray[tuple[int], np.dtype[np.intp]]:
    """
    Match the unmasked elements of x and y from the closest without duplicates.

    Parameters
    ----------
    x : np.ndarray[tuple[int], np.dtype[TNumber]]
        The first array of shape (n,).
    x_mask : np.ndarray[tuple[int], np.dtype[np.bool_]]
        Boolean mask of shape (n,) for ``x`` (True means masked/vacant).
    y : np.ndarray[tuple[int], np.dtype[TNumber]]
        The second array of shape (m,). Must have ``m <= n``.

    Returns
    -------
    np.ndarray[tuple[int], np.dtype[np.intp]]
        Integer index array of shape (n,), with ``-1`` for unmatched slots.
        When ``result[i] >= 0``, ``(x[i], y[result[i]])`` is the matched pair.
        If ``(~x_mask).sum() < len(y)``, the indices of the remaining ``y``
        elements are placed into masked slots of ``x``.

    """
    if x.ndim != 1:
        raise ValueError("x.ndim should be 1")
    if x_mask.ndim != 1:
        raise ValueError("x_mask.ndim should be 1")
    if y.ndim != 1:
        raise ValueError("y.ndim should be 1")
    if x.shape[0] != x_mask.shape[0]:
        raise ValueError("x and x_mask must have the same length")
    if x.shape[0] < y.shape[0]:
        raise ValueError("x.shape[0] < y.shape[0]")

    result, col_used, n_active = _argmatch_core(x, x_mask, y)
    if y.shape[0] > n_active:
        slot = 0
        for j in range(y.shape[0]):
            if not col_used[j]:
                while not x_mask[slot]:
                    slot += 1
                result[slot] = j
                slot += 1
    return result


def _flatten_eigvals(
    eigvals: Sequence[Sequence[TNumber]] | np.ndarray[tuple[int, int], np.dtype[TNumber]],
) -> tuple[
    np.ndarray[tuple[int], np.dtype[TNumber]],
    np.ndarray[tuple[int], np.dtype[np.intp]],
    int,
]:
    if isinstance(eigvals, np.ndarray) and eigvals.ndim == _NDIM_2D:
        common_dtype = np.common_type(eigvals, eigvals)
        arr = np.ascontiguousarray(eigvals, dtype=common_dtype)
        n_points, eig_max_count = arr.shape
        offsets = np.arange(n_points + 1, dtype=np.intp) * eig_max_count
        return arr.ravel(), offsets, eig_max_count

    eig_list = [np.asarray(eigs) for eigs in eigvals]
    if not eig_list:
        raise ValueError("eigvals must not be empty")
    common_dtype = np.common_type(*eig_list)
    lengths = np.array([len(eigs) for eigs in eig_list], dtype=np.intp)
    eig_max_count = int(lengths.max())
    offsets = np.empty(len(eig_list) + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    if offsets[-1] == 0:
        flat_eigs = np.empty(0, dtype=common_dtype)
    else:
        flat_eigs = np.concatenate(eig_list).astype(common_dtype, copy=False)
    return flat_eigs, offsets, eig_max_count


@njit(cache=True)
def _track_eigvals(
    flat_eigs: np.ndarray[tuple[int], np.dtype[TNumber]],
    offsets: np.ndarray[tuple[int], np.dtype[np.intp]],
    eig_max_count: int,
) -> tuple[
    np.ndarray[tuple[int, int], np.dtype[TNumber]],
    np.ndarray[tuple[int, int], np.dtype[np.bool_]],
]:
    n_points = offsets.shape[0] - 1
    out_data = np.full((n_points, eig_max_count), np.nan, dtype=flat_eigs.dtype)
    out_mask = np.ones((n_points, eig_max_count), dtype=np.bool_)
    if n_points == 0:
        return out_data, out_mask

    s0 = offsets[0]
    e0 = offsets[1]
    for j in range(e0 - s0):
        out_data[0, j] = flat_eigs[s0 + j]
        out_mask[0, j] = False

    for i in range(1, n_points):
        si = offsets[i]
        ei = offsets[i + 1]
        y = flat_eigs[si:ei]
        arg = argmatch_from_closest_masked(out_data[i - 1], out_mask[i - 1], y)
        for k in range(eig_max_count):
            j = arg[k]
            if j >= 0:
                out_data[i, k] = y[j]
                out_mask[i, k] = False
    return out_data, out_mask


def get_cycles(
    eigvals: Sequence[Sequence[TNumber]] | np.ndarray[tuple[int, int], np.dtype[TNumber]],
    /,
    *,
    decompose_threshold_diff_factor: float = 2,
    decompose_threshold_rate: float = 0.5,
) -> Cycles[TNumber]:
    """
    Get cycles from the eigenvalues for each point.

    Parameters
    ----------
    eigvals : Sequence[Sequence[TNumber]] | np.ndarray[tuple[int, int], np.dtype[TNumber]]
        A (ordered) sequence which contains the eigenvalues for each point.
    decompose_threshold_diff_factor : float, optional
        If the rate of elements which are closer than
        max(mean difference) * decompose_threshold_diff_factor
        is higher than decompose_threshold_rate,
        the cycle is decomposed, by default 2.
    decompose_threshold_rate : float, optional
        If the rate of elements which are closer than
        max(mean difference) * decompose_threshold_diff_factor
        is higher than decompose_threshold_rate,
        the cycle is decomposed, by default 0.5.

    Returns
    -------
    Cycles[TNumber]
        The tracked eigenvalue cycles and graph.

    """
    flat_eigs, offsets, eig_max_count = _flatten_eigvals(eigvals)
    del eigvals
    eigvals_data, eigvals_mask = _track_eigvals(flat_eigs, offsets, eig_max_count)

    # for each continuous eigenvalues sequences, find a sequence
    # which start is the closest to the end
    eigvals_c = eigvals_data[:, ~eigvals_mask.any(axis=0)]
    arg = argmatch_from_closest(eigvals_c[-1, :], eigvals_c[0, :])
    g = nx.DiGraph([(i, int(j)) for i, j in enumerate(arg) if j >= 0])
    cycles = list(nx.simple_cycles(g))

    # decompose cycles which are too close
    for cycle in cycles:
        mean_diff = np.max(np.mean(np.abs(np.diff(eigvals_c[:, cycle], axis=0)), axis=0))
        if np.all(
            np.mean(
                np.abs(eigvals_c[:, cycle[0]][:, None] - eigvals_c[:, cycle])
                < mean_diff * decompose_threshold_diff_factor,
                axis=0,
            )
            > decompose_threshold_rate
        ):
            g.remove_edges_from([
                (cycle[i], cycle[(i + 1) % len(cycle)]) for i in range(len(cycle))
            ])
            g.add_edges_from([(cycle[i], cycle[i]) for i in range(len(cycle))])
    cycles = list(nx.simple_cycles(g))

    # order by length
    cycles = sorted(cycles, key=len, reverse=True)
    return Cycles(
        cycles=[eigvals_c[:, cycle].swapaxes(0, 1) for cycle in cycles],
        graph=g,
        eigvals=eigvals_c.T,
        incomplete_eigvals=np.ma.masked_array(eigvals_data.T, mask=eigvals_mask.T),
    )
