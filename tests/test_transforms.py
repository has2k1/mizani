from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest
from numpy.testing import assert_equal

from mizani.breaks import breaks_extended, minor_breaks
from mizani.transforms import (
    asn_trans,
    atanh_trans,
    boxcox_trans,
    datetime_trans,
    exp_trans,
    gettrans,
    identity_trans,
    log1p_trans,
    log2_trans,
    log10_trans,
    log_trans,
    logit_trans,
    modulus_trans,
    pd_timedelta_trans,
    probability_trans,
    probit_trans,
    pseudo_log_trans,
    reciprocal_trans,
    reverse_trans,
    sqrt_trans,
    symlog_trans,
    timedelta_trans,
    trans,
)

arr = np.arange(1, 100)


def test_trans():
    with pytest.raises(TypeError):
        trans()  # type: ignore


def test_gettrans():
    t0 = identity_trans()
    t1 = gettrans(t0)
    t2 = gettrans(identity_trans)
    t3 = gettrans("identity")
    t4 = gettrans()
    assert all(
        x.__class__.__name__ == "identity_trans" for x in (t0, t1, t2, t3, t4)
    )

    with pytest.raises(ValueError):
        gettrans(object)


def _test_trans(trans, x, *args, **kwargs):
    t = gettrans(trans)
    xt = t.transform(x)
    x2 = t.inverse(xt)
    is_log_trans = "log" in t.__class__.__name__ and hasattr(t, "base")
    # round trip
    npt.assert_allclose(x, x2)
    major = t.breaks([min(x), max(x)])
    minor = t.minor_breaks(t.transform(major))
    # Breaks and they are finite
    assert len(major)
    if is_log_trans and int(t.base) == 2:
        # Minor breaks for base == 2
        assert len(minor) == 0
    else:
        assert len(minor)
    assert all(np.isfinite(major))
    assert all(np.isfinite(minor))
    # Not breaks outside the domain
    assert all(major >= t.domain[0])
    assert all(major <= t.domain[1])
    assert all(minor >= t.domain[0])
    assert all(minor <= t.domain[1])

    # We can convert the diff types to numerics
    xdiff_num = t.diff_type_to_num(np.diff(x))
    assert all(isinstance(val, (float, int, np.number)) for val in xdiff_num)


def test_asn_trans():
    _test_trans(asn_trans, arr * 0.01)


def test_atanh_trans():
    _test_trans(atanh_trans, arr * 0.001)


def test_boxcox_trans():
    _test_trans(boxcox_trans(0.5), arr * 10)
    _test_trans(boxcox_trans(1), arr)
    with pytest.raises(ValueError):
        x = np.arange(-4, 4)
        _test_trans(boxcox_trans(0.5), x)

    # Special case, small p and p = 0
    with pytest.warns(RuntimeWarning):
        _test_trans(boxcox_trans(1e-8), arr)
        _test_trans(boxcox_trans(0), arr)

    x = [0, 1, 2, 3]
    t = boxcox_trans(0)
    with pytest.warns(RuntimeWarning):
        xt = t.transform(x)
    xti = t.inverse(xt)
    assert np.isneginf(xt[0])
    npt.assert_array_almost_equal(x, xti)


def test_boxcox_integer_offset():
    x = np.array([0, 255], dtype=np.uint8)
    t = boxcox_trans(0.5, offset=1)
    npt.assert_allclose(t.transform(x), [0, 30])


def test_boxcox_integer_powers():
    x = np.array([1, 200], dtype=np.int16)
    t = boxcox_trans(2)
    npt.assert_allclose(t.transform(x), [0, 19999.5])
    npt.assert_allclose(boxcox_trans(-1).transform([1, 2]), [0, 0.5])


def test_boxcox_integer_inverse():
    x = np.array([0, 20000], dtype=np.int16)
    npt.assert_allclose(boxcox_trans(2).inverse(x), [1, np.sqrt(40001)])


def test_modulus_trans():
    _test_trans(modulus_trans(0), arr)
    _test_trans(modulus_trans(0.5), arr * 10)


def test_exp_trans():
    _test_trans(exp_trans, arr)

    exp2_trans = exp_trans(2)
    _test_trans(exp2_trans, arr * 0.1)

    # Integer powers, including negative ones
    x = np.array([-2, -1, 0, 1])
    npt.assert_allclose(exp2_trans.transform(x), [0.25, 0.5, 1, 2])


def test_identity_trans():
    _test_trans(identity_trans, arr)
    assert identity_trans().format([1, 2, 3]) == ["1", "2", "3"]


def test_log10_trans():
    _test_trans(log10_trans, arr)

    # Integer powers, including negative ones
    x = np.array([-2, -1, 0, 1])
    npt.assert_allclose(log10_trans().inverse(x), [0.01, 0.1, 1, 10])


def test_log1p_trans():
    _test_trans(log1p_trans, arr)


def test_log2_trans():
    _test_trans(log2_trans, arr)


def test_log_trans():
    _test_trans(log_trans, arr)


def test_reverse_trans():
    _test_trans(reverse_trans, arr)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64])
def test_reverse_trans_unsigned(dtype):
    t = reverse_trans()
    x = np.array([0, 1, 255], dtype=dtype)
    expected = [0, -1, -255]
    npt.assert_array_equal(t.transform(x), expected)
    npt.assert_array_equal(t.inverse(x), expected)


def test_reverse_trans_nullable_unsigned():
    x = pd.Series([1, None, 3], index=list("abc"), dtype="UInt8")
    expected = pd.Series([-1, None, -3], index=x.index, dtype="Float64")
    pd.testing.assert_series_equal(reverse_trans().transform(x), expected)


def test_sqrt_trans():
    _test_trans(sqrt_trans, arr)


def test_logn_trans():
    log3_trans = log_trans(3)
    _test_trans(log3_trans, arr)

    log4_trans = log_trans(
        4,
        domain=(0.1, 100),
        breaks_func=breaks_extended(),
        minor_breaks_func=minor_breaks(),
    )
    _test_trans(log4_trans, arr)


def test_reciprocal_trans():
    x = np.arange(10, 21)
    _test_trans(reciprocal_trans, x)


def test_pseudo_log_trans():
    p = np.arange(-4, 4)
    pos = [10 ** int(x) for x in p]
    arr = np.hstack([-np.array(pos[::-1]), pos])
    _test_trans(pseudo_log_trans, arr)
    _test_trans(pseudo_log_trans(base=16), arr)


def test_symlog_trans():
    p = np.arange(-4, 4)
    pos = [10 ** int(x) for x in p]
    arr = np.hstack([-np.array(pos[::-1]), pos])
    _test_trans(symlog_trans, arr)

    trans = symlog_trans()
    small = np.array([-1e-20, 0.0, 1e-20])
    npt.assert_allclose(trans.inverse(trans.transform(small)), small, atol=0)


def test_probability_trans():
    with pytest.raises(ValueError):
        t = probability_trans("unknown_distribution")

    # The quantiles of the normal are centered at p = 0.5 and
    # the values either end of it are symmetric
    p = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    t = probability_trans("norm")
    x = t.transform(p)
    npt.assert_allclose(x[3], 0, atol=1e-12)
    npt.assert_allclose(x[:3], -x[-3:][::-1])
    npt.assert_allclose(t.inverse(x), p)

    # Parameters of the distribution
    t = probability_trans("norm", loc=2, scale=3)
    npt.assert_allclose(t.transform(p), 2 + 3 * x)


@pytest.mark.parametrize("name", ["logit", "probit"])
def test_logit_probit_trans(name):
    t = gettrans(name)
    p = np.arange(1, 10) / 10
    npt.assert_allclose(t.inverse(t.transform(p)), p)

    major = t.breaks((0.1, 0.9))
    minor = t.inverse(t.minor_breaks(t.transform(major)))
    assert len(major) and len(minor)
    assert all((major >= 0) & (major <= 1))
    assert all((minor > 0) & (minor < 1))

    # Limits outside the domain
    major = t.breaks((-1, 2))
    assert all((major >= 0) & (major <= 1))


def test_logit_trans_is_log_odds():
    p = np.array([0.1, 0.5, 0.9])
    npt.assert_allclose(
        logit_trans().transform(p), np.log(p / (1 - p)), atol=1e-12
    )


def test_probit_trans_is_normal_quantile():
    npt.assert_allclose(
        probit_trans().transform([0.025, 0.5, 0.975]),
        [-1.959964, 0, 1.959964],
        atol=1e-6,
    )


def test_datetime_trans():
    UTC = ZoneInfo("UTC")

    x = [datetime(year, 1, 1, tzinfo=UTC) for year in [2010, 2015, 2020, 2026]]
    t = datetime_trans()
    xt = t.transform(x)
    x2 = t.inverse(xt)
    assert all(a == b for a, b in zip(x, x2))

    # numpy datetime64
    x = [np.datetime64(i, "D") for i in range(1, 11)]
    t = datetime_trans()
    xt = t.transform(x)
    x2 = t.inverse(xt)
    assert all(isinstance(val, datetime) for val in x2)

    # pandas timestamp
    x = pd.date_range(start="1/1/2022", end="1/2/2022", freq="3h", tz="EST")
    t = datetime_trans()
    xt = t.transform(x)
    x2 = t.inverse(xt)
    assert all(x == x2)

    # Irregular index
    s = pd.Series(x, index=range(11, len(x) + 11))
    st = t.transform(s)
    s2 = t.inverse(st)
    assert all(s == s2)

    sdiff_num = t.diff_type_to_num(s.diff())
    assert all(isinstance(val, (float, int, np.number)) for val in sdiff_num)


def test_datetime_trans_tz():
    EST = ZoneInfo("EST")
    UTC = ZoneInfo("UTC")

    x = [datetime(2022, 1, 1, 0 + 3 * i, 0, 0, tzinfo=EST) for i in range(8)]

    # Same trans as data
    t = datetime_trans()
    x2 = t.inverse(t.transform(x))
    assert_equal(x, x2)
    assert all(val.tzinfo == EST for val in x2)

    # UTC trans
    t = datetime_trans(UTC)
    x2 = t.inverse(t.transform(x))
    assert_equal(x, x2)
    assert all(val.tzinfo == UTC for val in x2)

    t = datetime_trans("MST")
    assert t.tzinfo == t.tz
    assert_equal(t.transform([]), np.array([]))


def test_timedelta_trans():
    x = [timedelta(days=i) for i in range(1, 11)]
    t = timedelta_trans()
    xt = t.transform(x)
    x2 = t.inverse(xt)
    assert all(a == b for a, b in zip(x, x2))

    s = pd.Series(x)
    st = t.transform(s)
    s2 = t.inverse(st)
    assert all(a == b for a, b in zip(s, s2))

    sdiff_num = t.diff_type_to_num(s.diff())
    assert all(isinstance(val, (float, int, np.number)) for val in sdiff_num)


def test_timedelta_breaks_outside_nanosecond_range() -> None:
    t = timedelta_trans()
    limits = (timedelta(days=199_999.5), timedelta(days=200_000.5))
    # Older pandas versions require an explicit resolution for large values.
    ticks = t.breaks(tuple(pd.Timedelta(np.timedelta64(x)) for x in limits))
    expected = t.breaks(limits)
    assert timedelta(days=200_000) in ticks
    assert_equal(ticks, expected)
    assert t.format(ticks) == t.format(expected)


def test_timedelta_breaks_nanoseconds() -> None:
    t = timedelta_trans()
    ticks = t.breaks((pd.Timedelta(0, "ns"), pd.Timedelta(25, "ns")))
    ns = range(0, 26, 5)
    assert_equal(ticks, [pd.Timedelta(n, "ns") for n in ns])
    assert t.format(ticks) == [f"{n} ns" for n in ns]


def test_pd_timedelta_trans():
    x = [timedelta(days=i) for i in range(1, 11)]
    t = pd_timedelta_trans()
    xt = t.transform(x)
    x2 = t.inverse(xt)
    assert all(a == b for a, b in zip(x, x2))

    s = pd.Series(x)
    st = t.transform(s)
    s2 = t.inverse(st)
    assert all(a == b for a, b in zip(s, s2))

    sdiff_num = t.diff_type_to_num(s.diff())
    assert all(isinstance(val, (float, int, np.number)) for val in sdiff_num)
