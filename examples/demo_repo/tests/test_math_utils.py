"""Tests for math_utils."""

from math_utils import add, divide


def test_add():
    assert add(1, 2) == 3


def test_divide_by_zero():
    try:
        divide(1, 0)
    except ZeroDivisionError:
        return
    raise AssertionError("expected ZeroDivisionError")
