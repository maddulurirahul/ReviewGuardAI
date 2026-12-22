"""Tiny demo application used by ReviewGuard AI's Repository page."""

from math_utils import add, divide


def greet(name):
    if not name:
        raise ValueError("name must not be empty")
    return "Hello " + name


if __name__ == "__main__":
    print(greet("World"), add(1, 2), divide(10, 2))
