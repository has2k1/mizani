"""
Limiting data values for a palette
"""

from __future__ import annotations

import datetime
import sys
from copy import copy
from typing import TYPE_CHECKING, overload

import numpy as np

from ._pandas import is_series
from .utils import get_null_value

if TYPE_CHECKING:
    from typing import Any

    import pandas as pd

    from mizani.typing import (
        FloatArrayLike,
        NDArrayFloat,
        TFloatVector,
    )


__all__ = [
    "censor",
    "expand_range",
    "rescale",
    "rescale_max",
    "rescale_mid",
    "squish_infinite",
    "zero_range",
    "expand_range_distinct",
    "squish",
]

EPSILON = sys.float_info.epsilon


def rescale(
    x: FloatArrayLike,
    to: tuple[float, float] = (0, 1),
    _from: tuple[float, float] | None = None,
) -> NDArrayFloat:
    """
    Rescale numeric vector to have specified minimum and maximum.

    Parameters
    ----------
    x : array_like | numeric
        1D vector of values to manipulate.
    to : tuple
        output range (numeric vector of length two)
    _from : tuple
        input range (numeric vector of length two).
        If not given, is calculated from the range of x

    Returns
    -------
    out : array_like
        Rescaled values

    Examples
    --------
    >>> from mizani.bounds import rescale
    >>> x = [0, 2, 4, 6, 8, 10]
    >>> rescale(x)
    array([0. , 0.2, 0.4, 0.6, 0.8, 1. ])
    >>> rescale(x, to=(0, 2))
    array([0. , 0.4, 0.8, 1.2, 1.6, 2. ])
    >>> rescale(x, to=(0, 2), _from=(0, 20))
    array([0. , 0.2, 0.4, 0.6, 0.8, 1. ])
    """
    __from = (np.nanmin(x), np.nanmax(x)) if _from is None else _from
    return np.interp(x, __from, to)  # pyright: ignore[reportReturnType]


def rescale_mid(
    x: FloatArrayLike,
    to: tuple[float, float] = (0, 1),
    _from: tuple[float, float] | None = None,
    mid: float = 0,
) -> NDArrayFloat:
    """
    Rescale numeric vector to have specified minimum, midpoint,
    and maximum.

    Parameters
    ----------
    x : array_like
        1D vector of values to manipulate.
    to : tuple
        output range (numeric vector of length two)
    _from : tuple
        input range (numeric vector of length two).
        If not given, is calculated from the range of x
    mid	: numeric
        mid-point of input range

    Returns
    -------
    out : array_like
        Rescaled values

    Examples
    --------
    >>> from mizani.bounds import rescale_mid
    >>> rescale_mid([1, 2, 3], mid=1)
    array([0.5 , 0.75, 1.  ])
    >>> rescale_mid([1, 2, 3], mid=2)
    array([0. , 0.5, 1. ])

    `rescale_mid` does have the same signature as `rescale` and
    `rescale_max`. In cases where we need a compatible function with
    the same signature, we use a closure around the extra `mid` argument.

    >>> def rescale_mid_compat(mid):
    ...     def _rescale(x, to=(0, 1), _from=None):
    ...         return rescale_mid(x, to, _from, mid=mid)
    ...     return _rescale
    >>> rescale_mid2 = rescale_mid_compat(mid=2)
    >>> rescale_mid2([1, 2, 3])
    array([0. , 0.5, 1. ])
    """
    __from: NDArrayFloat = np.array(
        (np.nanmin(x), np.nanmax(x)) if _from is None else _from
    )

    if zero_range(__from) or zero_range(to):  # type: ignore
        out = np.where(np.isnan(x), np.nan, np.mean(to))
    else:
        extent = 2 * np.max(np.abs(__from - mid))
        out = (np.asarray(x) - mid) / extent * np.diff(to) + np.mean(to)

    return out


def rescale_max(
    x: FloatArrayLike,
    to: tuple[float, float] = (0, 1),
    _from: tuple[float, float] | None = None,
) -> NDArrayFloat:
    """
    Rescale numeric vector to have specified maximum.

    Parameters
    ----------
    x : array_like
        1D vector of values to manipulate.
    to : tuple
        output range (numeric vector of length two)
    _from : tuple
        input range (numeric vector of length two).
        If not given, is calculated from the range of x.
        Only the 2nd (max) element is essential to the
        output.

    Returns
    -------
    out : array_like
        Rescaled values

    Examples
    --------
    >>> import numpy as np
    >>> from mizani.bounds import rescale_max
    >>> x = np.array([0, 2, 4, 6, 8, 10])
    >>> rescale_max(x, (0, 3))
    array([0. , 0.6, 1.2, 1.8, 2.4, 3. ])

    Only the 2nd (max) element of the parameters `to`
    and `_from` are essential to the output.

    >>> rescale_max(x, (1, 3))
    array([0. , 0.6, 1.2, 1.8, 2.4, 3. ])
    >>> rescale_max(x, (0, 20))
    array([ 0.,  4.,  8., 12., 16., 20.])

    If `max(x) < _from[1]` then values will be
    scaled beyond the requested maximum (`to[1]`).

    >>> rescale_max(x, to=(1, 3), _from=(-1, 6))
    array([0., 1., 2., 3., 4., 5.])

    If the values are the same, they taken on the requested maximum.
    This includes an array of all zeros.

    >>> rescale_max(np.array([5, 5, 5]))
    array([1., 1., 1.])
    >>> rescale_max(np.array([0, 0, 0]))
    array([1., 1., 1.])
    """
    x = np.asarray(x)
    if _from is None:
        _from = np.nanmin(x), np.nanmax(x)  # type: ignore
        assert _from is not None  # type narrowing

    if np.any(x < 0):
        out = rescale(x, (0, to[1]), _from)
    elif _from[1] == 0 and np.all((x == 0) | np.isnan(x)):
        out = np.where(np.isnan(x), np.nan, to[1])
    else:
        out = x / _from[1] * to[1]

    return out


def squish_infinite(
    x: FloatArrayLike, range: tuple[float, float] = (0, 1)
) -> NDArrayFloat:
    """
    Truncate infinite values to a range.

    Parameters
    ----------
    x : array_like
        Values that should have infinities squished.
    range : tuple
        The range onto which to squish the infinites.
        Must be of size 2.

    Returns
    -------
    out : array_like
        Values with infinites squished.

    Examples
    --------
    >>> import numpy as np
    >>> from mizani.bounds import squish_infinite
    >>> arr1 = np.array([0, .5, .25, np.inf, .44])
    >>> arr2 = np.array([0, -np.inf, .5, .25, np.inf])
    >>> squish_infinite(arr1)
    array([0.  , 0.5 , 0.25, 1.  , 0.44])
    >>> squish_infinite(arr2, (-10, 9))
    array([  0.  , -10.  ,   0.5 ,   0.25,   9.  ])
    """
    if is_series(x):
        _x = x.to_numpy().copy().astype(float)
    else:
        _x = np.array(x, copy=True).astype(float)
    _x[np.isneginf(_x)] = range[0]
    _x[np.isposinf(_x)] = range[1]
    return _x


def squish(
    x: FloatArrayLike,
    range: tuple[float, float] = (0, 1),
    only_finite: bool = True,
) -> NDArrayFloat:
    """
    Squish values into range.

    Parameters
    ----------
    x : array_like
        Values that should have out of range values squished.
    range : tuple
        The range onto which to squish the values.
    only_finite: boolean
        When true, only squishes finite values.

    Returns
    -------
    out : array_like
        Values with out of range values squished.

    Examples
    --------
    >>> import numpy as np
    >>> from mizani.bounds import squish
    >>> squish([-1.5, 0.2, 0.8, 1.0, 1.2])
    array([0. , 0.2, 0.8, 1. , 1. ])
    >>> squish([-np.inf, -1.5, 0.2, 0.8, 1.0, np.inf], only_finite=False)
    array([0. , 0. , 0.2, 0.8, 1. , 1. ])
    """
    if is_series(x):
        _x = x.to_numpy().copy().astype(float)
    else:
        _x = np.array(x, copy=True).astype(float)
    finite = np.isfinite(_x) if only_finite else True
    _x[np.logical_and(_x < range[0], finite)] = range[0]
    _x[np.logical_and(_x > range[1], finite)] = range[1]
    return _x


def censor(
    x: TFloatVector,
    range: tuple[float, float] = (0, 1),
    only_finite: bool = True,
) -> TFloatVector:
    """
    Replace out-of-range values with missing values

    Parameters
    ----------
    x : array_like
        Values to manipulate
    range : tuple
        (min, max) giving desired output range
    only_finite : bool
        If True (the default), will only modify
        finite values.

    Returns
    -------
    x : array_like
        Censored array

    Notes
    -----
    All values in `x` should be of the same type. `only_finite` parameter
    is not considered for Datetime and Timedelta types.

    The **NULL** type object depends on the type of values in **x**.

    - [](`float`) - `float('nan')`
    - [](`int`) - `float('nan')`
    - [](`datetime.datetime`) : `np.datetime64(NaT)`
    - [](`datetime.timedelta`) : `np.timedelta64(NaT)`

    If any value falls outside the range, a NumPy array or pandas Series
    with dtype `uint64` becomes `float64` in the result. This can round
    in-range integers above `2**53`. To preserve them exactly, use a
    pandas Series with the nullable `UInt64` dtype.

    Examples
    --------
    >>> import numpy as np
    >>> from mizani.bounds import censor
    >>> a = np.array([1, 2, np.inf, 3, 4, -np.inf, 5])
    >>> censor(a, (0, 10))
    array([  1.,   2.,  inf,   3.,   4., -inf,   5.])
    >>> censor(a, (0, 10), False)
    array([ 1.,  2., nan,  3.,  4., nan,  5.])
    >>> censor(a, (2, 4))
    array([ nan,   2.,  inf,   3.,   4., -inf,  nan])
    """
    res = copy(x)
    if not len(x):
        return res

    null = get_null_value(x)

    if only_finite:
        try:
            finite = np.isfinite(x)
        except TypeError:
            finite = np.repeat(True, len(x))
    else:
        finite = np.repeat(True, len(x))

    # Ignore RuntimeWarning when x contains nans
    with np.errstate(invalid="ignore"):
        outside = (x < range[0]) | (x > range[1])
    bool_idx = finite & outside
    if bool_idx.any():
        if res.dtype == int or (
            isinstance(res, np.ndarray) and res.dtype.kind == "u"
        ):
            res = res.astype(float)
        res[bool_idx] = null  # pyright: ignore[reportCallIssue,reportArgumentType]
    return res


def _as_python_int(value: Any) -> Any:
    # Use unbounded integers for range arithmetic. np.timedelta64 is
    # also an np.integer, but its units must be preserved.
    if isinstance(value, np.integer) and value.dtype.kind in "iu":
        return int(value)
    return value


def zero_range(x: tuple[Any, Any], tol: float = EPSILON * 100) -> bool:
    """
    Determine if range of vector is close to zero.

    Parameters
    ----------
    x : array_like
        Value(s) to check. If it is an array_like, it
        should be of length 2.
    tol : float
        Tolerance. Default tolerance is the
        [machine epsilon](https://en.wikipedia.org/wiki/Machine_epsilon)
        times $10^2$.

    Returns
    -------
    out : bool
        Whether `x` has zero range.

    Examples
    --------
    >>> from mizani.bounds import zero_range
    >>> zero_range([1, 1])
    True
    >>> zero_range([1, 2])
    False
    >>> zero_range([1, 2], tol=2)
    True
    """
    if x[0] > x[1]:
        x = x[1], x[0]

    # datetime - pandas, cpython
    if isinstance(x[0], datetime.datetime):
        from mizani._datetime.utils import datetime_to_num

        l, h = datetime_to_num(x)
        return l == h
    # datetime - numpy
    elif isinstance(x[0], np.datetime64):
        return x[0] == x[1]
    # timedelta - pandas, cpython
    elif isinstance(x[0], datetime.timedelta):
        return x[0].total_seconds() == x[1].total_seconds()
    elif not isinstance(x[0], (float, int, np.number)):
        raise TypeError(
            "zero_range objects cannot work with objects of type '{}'".format(
                type(x[0])
            )
        )
    else:
        low, high = map(_as_python_int, x)

    if any(np.isnan((low, high))):
        return True

    if low == high:
        return True

    if any(np.isinf((low, high))):
        return False

    low_abs = abs(low)
    if low_abs == 0:
        return False

    return bool(((high - low) / low_abs) < tol)


@overload
def expand_range(
    range: tuple[float, float],
    mul: float = 0,
    add: float | None = None,
    zero_width: float = 1,
) -> tuple[float, float]: ...


@overload
def expand_range(
    range: tuple[pd.Timestamp, pd.Timestamp],
    mul: float = 0,
    add: pd.Timedelta | None = None,
    zero_width: pd.Timedelta = ...,
) -> tuple[pd.Timestamp, pd.Timestamp]: ...


@overload
def expand_range(
    range: tuple[datetime.datetime, datetime.datetime],
    mul: float = 0,
    add: datetime.timedelta | None = None,
    zero_width: datetime.timedelta = ...,
) -> tuple[datetime.datetime, datetime.datetime]: ...


@overload
def expand_range(
    range: tuple[np.datetime64, np.datetime64],
    mul: float = 0,
    add: np.timedelta64 | None = None,
    zero_width: np.timedelta64 = ...,
) -> tuple[np.datetime64, np.datetime64]: ...


@overload
def expand_range(
    range: tuple[pd.Timedelta, pd.Timedelta],
    mul: float = 0,
    add: pd.Timedelta | None = None,
    zero_width: pd.Timedelta = ...,
) -> tuple[pd.Timedelta, pd.Timedelta]: ...


@overload
def expand_range(
    range: tuple[datetime.timedelta, datetime.timedelta],
    mul: float = 0,
    add: datetime.timedelta | None = None,
    zero_width: datetime.timedelta = ...,
) -> tuple[datetime.timedelta, datetime.timedelta]: ...


@overload
def expand_range(
    range: tuple[np.timedelta64, np.timedelta64],
    mul: float = 0,
    add: np.timedelta64 | None = None,
    zero_width: np.timedelta64 = ...,
) -> tuple[np.timedelta64, np.timedelta64]: ...


def expand_range(
    range: tuple[Any, Any],
    mul: float = 0,
    add: Any | None = None,
    zero_width: Any = 1,
) -> tuple[Any, Any]:
    """
    Expand a range with a multiplicative or additive constant

    Parameters
    ----------
    range : tuple
        Range of data. Size 2.
    mul : int | float
        Multiplicative constant
    add : int | float | timedelta
        Additive constant. If omitted, do not add a constant.
    zero_width : int | float | timedelta
        Distance to use if range has zero width

    Returns
    -------
    out : tuple
        Expanded range

    Notes
    -----
    If expanding *datetime* or *timedelta* types, **add** and
    **zero_width** must be suitable *timedeltas* i.e. You should
    not mix types between **Numpy**, **Pandas** and the
    [](`datetime`) module.

    Examples
    --------
    >>> from mizani.bounds import expand_range
    >>> expand_range((3, 8))
    (3, 8)
    >>> expand_range((0, 10), mul=0.1)
    (-1.0, 11.0)
    >>> expand_range((0, 10), add=2)
    (-2, 12)
    >>> expand_range((0, 10), mul=.1, add=2)
    (-3.0, 13.0)
    >>> expand_range((0, 1))
    (0, 1)

    When the range has zero width

    >>> expand_range((5, 5))
    (4.5, 5.5)
    """
    low, high = map(_as_python_int, range)

    # The expansion cases
    if zero_range((low, high)):
        new = low - zero_width / 2, low + zero_width / 2
    else:
        dx = (high - low) * _as_python_int(mul)
        if add is not None:
            dx += _as_python_int(add)
        new = low - dx, high + dx

    return new


def expand_range_distinct(
    range: tuple[float, float],
    expand: (tuple[float, float] | tuple[float, float, float, float]) = (
        0,
        0,
        0,
        0,
    ),
    zero_width: float = 1,
) -> tuple[float, float]:
    """
    Expand a range with a multiplicative or additive constants

    Similar to [](`~mizani.bounds.expand_range`) but both sides of the range
    expanded using different constants

    Parameters
    ----------
    range : tuple
        Range of data. Size 2
    expand : tuple
        Length 2 or 4. If length is 2, then the same constants
        are used for both sides. If length is 4 then the first
        two are are the Multiplicative (*mul*) and Additive (*add*)
        constants for the lower limit, and the second two are
        the constants for the upper limit.
    zero_width : int | float | timedelta
        Distance to use if range has zero width

    Returns
    -------
    out : tuple
        Expanded range

    Examples
    --------
    >>> from mizani.bounds import expand_range_distinct
    >>> expand_range_distinct((3, 8))
    (3, 8)
    >>> expand_range_distinct((0, 10), (0.1, 0))
    (-1.0, 11.0)
    >>> expand_range_distinct((0, 10), (0.1, 0, 0.1, 0))
    (-1.0, 11.0)
    >>> expand_range_distinct((0, 10), (0.1, 0, 0, 0))
    (-1.0, 10)
    >>> expand_range_distinct((0, 10), (0, 2))
    (-2, 12)
    >>> expand_range_distinct((0, 10), (0, 2, 0, 2))
    (-2, 12)
    >>> expand_range_distinct((0, 10), (0, 0, 0, 2))
    (0, 12)
    >>> expand_range_distinct((0, 10), (.1, 2))
    (-3.0, 13.0)
    >>> expand_range_distinct((0, 10), (.1, 2, .1, 2))
    (-3.0, 13.0)
    >>> expand_range_distinct((0, 10), (0, 0, .1, 2))
    (0, 13.0)
    """

    if len(expand) == 2:
        low_mul = high_mul = expand[0]
        low_add = high_add = expand[1]
    else:
        low_mul, low_add, high_mul, high_add = expand

    lower = expand_range(range, low_mul, low_add, zero_width)[0]
    upper = expand_range(range, high_mul, high_add, zero_width)[1]
    return (lower, upper)
