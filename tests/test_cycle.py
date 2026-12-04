import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from epsearch import get_cycles
from epsearch._cycle import argmatch_from_closest, argmatch_from_closest_masked


def test_cycle():
    eigval = [
        [-5, 1, 2, 3],
        [
            3.1,
            1.1,
            2.1,
        ],
        [-1.2, 0.2, 1.2, 2.2, 3.2],
        [1.1, 2.1, 3.1],
    ]
    cycles_expected = np.asarray(
        [[1, 1.1, 1.2, 1.1], [2, 2.1, 2.2, 2.1], [3, 3.1, 3.2, 3.1]],
    )
    cycles = get_cycles(eigval)  # type: ignore
    assert cycles.eigvals.shape == (3, 4)
    assert_allclose(cycles.eigvals, cycles_expected)


def test_defective():
    eigval = [
        [1, 1],
        [1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1],
        [1, 2],
    ]
    cycles_expected = np.asarray([[1, 1, 1, 1, 1], [1, 1, 1, 1, 2]])
    cycles = get_cycles(eigval)  # type: ignore
    assert cycles.eigvals.shape == (2, 5)
    assert_allclose(cycles.eigvals, cycles_expected)


def test_get_cycles_2d_array_and_ragged():
    arr = np.array([[1.0 + 0j, 2.0 + 0j], [2.1 + 0.1j, 0.9 - 0.1j]])
    cycles = get_cycles(arr)
    assert cycles.eigvals.shape == (2, 2)
    assert_allclose(cycles.eigvals, [[1.0 + 0j, 0.9 - 0.1j], [2.0 + 0j, 2.1 + 0.1j]])

    growing = get_cycles([[1.0], [1.0, 2.0], [1.0, 2.0, 3.0, 4.0]])  # type: ignore
    assert growing.eigvals.shape == (1, 3)
    assert_allclose(growing.eigvals, [[1.0, 1.0, 1.0]])
    assert growing.incomplete_eigvals.shape == (4, 3)
    assert_array_equal(
        growing.incomplete_eigvals.mask,
        [[False, False, False], [True, False, False], [True, True, False], [True, True, False]],
    )

    with_empty = get_cycles([[1.0, 2.0], [], [1.0, 2.0]])  # type: ignore
    assert with_empty.eigvals.shape == (0, 3)
    assert with_empty.cycles == []
    assert_array_equal(
        with_empty.incomplete_eigvals.mask,
        [[False, True, False], [False, True, False]],
    )


@pytest.mark.parametrize(
    "x, y, expected",
    [
        (
            np.array([1, 2, 3]),
            np.array([2, 3, 1]),
            np.array([2, 0, 1]),
        ),
        (
            np.array([1, 2, 3]),
            np.array([1, 2, 3, 4]),
            np.array([0, 1, 2]),
        ),
        (
            np.array([10.0, 1.0, 2.0]),
            np.array([2.1, 0.9]),
            np.array([-1, 1, 0]),
        ),
        (
            np.array([1 + 2j, -1 + 0j, 3 - 4j]),
            np.array([3.1 - 4j, -0.9 + 0.1j, 1.0 + 2.1j]),
            np.array([2, 1, 0]),
        ),
        (
            np.array([1.0, 1.0, 2.0, 1.0]),
            np.array([2.0, 1.0, 1.0]),
            np.array([1, 2, 0, -1]),
        ),
        (
            np.array([], dtype=np.float64),
            np.array([1.0, 2.0]),
            np.array([], dtype=np.intp),
        ),
        (
            np.array([1.0, 2.0]),
            np.array([], dtype=np.float64),
            np.array([-1, -1], dtype=np.intp),
        ),
        (
            np.array([1, 3], dtype=np.int64),
            np.array([3.1 + 0j, 0.9 + 0j], dtype=np.complex128),
            np.array([1, 0]),
        ),
    ],
)
def test_match_from_closest(
    x: NDArray[np.number], y: NDArray[np.number], expected: NDArray[np.number]
) -> None:
    result = argmatch_from_closest(x, y)
    assert_allclose(result, expected)


@pytest.mark.parametrize(
    "x, x_mask, y, expected",
    [
        # n_active (2) < len(y) (3) <= x_mask.sum() (3): previously dropped remaining y
        (
            np.array([1.0, np.nan, 10.0, np.nan, np.nan]),
            np.array([False, True, False, True, True]),
            np.array([10.1, 5.0, 1.1]),
            np.array([2, 1, 0, -1, -1]),
        ),
        # Shrinking: len(y) < n_active -> unmatched active slots get -1
        (
            np.array([1.0, np.nan, 10.0, 20.0]),
            np.array([False, True, False, False]),
            np.array([10.2, 0.9]),
            np.array([1, -1, 0, -1]),
        ),
        # All masked x: incoming y fills first len(y) slots
        (
            np.array([np.nan, np.nan, np.nan]),
            np.array([True, True, True]),
            np.array([7.0, 8.0]),
            np.array([0, 1, -1]),
        ),
    ],
)
def test_match_from_closest_masked(
    x: NDArray[np.number],
    x_mask: NDArray[np.bool_],
    y: NDArray[np.number],
    expected: NDArray[np.intp],
) -> None:
    result = argmatch_from_closest_masked(x, x_mask, y)
    assert_array_equal(result, expected)


def test_argmatch_validation_errors() -> None:
    with pytest.raises(ValueError, match=r"x\.ndim"):
        argmatch_from_closest(np.zeros((2, 2)), np.array([1.0]))  # type: ignore
    with pytest.raises(ValueError, match=r"y\.ndim"):
        argmatch_from_closest(np.array([1.0]), np.zeros((2, 2)))  # type: ignore

    x = np.array([1.0, 2.0])
    m = np.array([False, True])
    y = np.array([1.0])
    with pytest.raises(ValueError, match=r"x\.ndim"):
        argmatch_from_closest_masked(np.zeros((2, 2)), m, y)  # type: ignore
    with pytest.raises(ValueError, match=r"x_mask\.ndim"):
        argmatch_from_closest_masked(x, np.zeros((2, 2), dtype=bool), y)  # type: ignore
    with pytest.raises(ValueError, match=r"y\.ndim"):
        argmatch_from_closest_masked(x, m, np.zeros((2, 2)))  # type: ignore
    with pytest.raises(ValueError, match="same length"):
        argmatch_from_closest_masked(x, np.array([False]), y)
    with pytest.raises(ValueError, match=r"x\.shape\[0\] < y\.shape\[0\]"):
        argmatch_from_closest_masked(x, m, np.array([1.0, 2.0, 3.0]))
