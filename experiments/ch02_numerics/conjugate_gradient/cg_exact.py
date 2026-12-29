"""Replay Shewchuk (1994), equation (4), figures 8 and 30, in rational arithmetic."""
from fractions import Fraction


def apply_matrix(v):
    x, y = v
    return 3*x + 2*y, 2*x + 6*y


def dot(v, w):
    return sum(a*b for a, b in zip(v, w))


def update(v, scale, direction):
    return tuple(a + scale*b for a, b in zip(v, direction))


def main():
    x = (-2, -2)
    rhs = (2, -8)
    r = update(rhs, -1, apply_matrix(x))
    p = r
    steps = []
    for k in range(2):
        ap = apply_matrix(p)
        alpha = Fraction(dot(r, r), dot(p, ap))
        x = update(x, alpha, p)
        residual = update(r, -alpha, ap)
        assert residual == update(rhs, -1, apply_matrix(x))
        assert dot(residual, r) == 0
        print(f"k={k}  alpha={alpha}  x={tuple(map(str,x))}  residual={tuple(map(str,residual))}")
        steps.append(alpha)
        if residual == (0, 0):
            break
        beta = Fraction(dot(residual, residual), dot(r, r))
        new_direction = update(residual, beta, p)
        assert dot(new_direction, ap) == 0
        print(f"beta={beta}  p_new^T A p_old={dot(new_direction,ap)}")
        r, p = residual, new_direction
    assert steps == [Fraction(13, 75), Fraction(75, 182)]
    assert x == (2, -2) and residual == (0, 0)


if __name__ == '__main__':
    main()
