"""Recompute Baydin et al. Tables 2–3 and Prince's Chapter 7.1 notebook."""
from math import cos, exp, isclose, log, sin
import json


def baydin(x1, x2):
    return log(x1) + x1 * x2 - sin(x2)


def prince(x, bias, weight):
    f0 = bias[0] + weight[0] * x
    h1 = sin(f0)
    f1 = bias[1] + weight[1] * h1
    h2 = exp(f1)
    f2 = bias[2] + weight[2] * h2
    h3 = cos(f2)
    f3 = bias[3] + weight[3] * h3
    return f0, h1, f1, h2, f2, h3, f3


def central_gradient(function, params):
    step = 1e-6
    gradient = []
    for i in range(len(params)):
        plus, minus = list(params), list(params)
        plus[i] += step
        minus[i] -= step
        gradient.append((function(plus) - function(minus)) / (2 * step))
    return gradient


def main():
    x1, x2 = 2, 5
    # The product feeds both inputs. The log and sin have one input each.
    baydin_grad = [x2 + 1 / x1, -cos(x2) + x1]
    fd = central_gradient(lambda xy: baydin(*xy), [x1, x2])
    assert all(isclose(a, b, abs_tol=2e-8) for a, b in zip(baydin_grad, fd))

    # Values in the author's official 7_1 notebook, not fitted parameters.
    x, y = 2.3, 2.0
    bias = [1, 2, -3, 0.4]
    weight = [0.1, -0.4, 2, 3]
    tr = prince(x, bias, weight)
    f0, h1, _, h2, f2, h3, f3 = tr
    q3 = 2 * (f3 - y)
    q2 = -q3 * weight[3] * sin(f2)
    q1 = q2 * weight[2] * h2
    q0 = q1 * weight[1] * cos(f0)
    db = [q0, q1, q2, q3]
    dw = [q * h for q, h in zip(db, [x, h1, h2, h3])]
    fd = central_gradient(lambda p: (prince(x, p[:4], p[4:])[-1] - y) ** 2,
                          bias + weight)
    assert all(isclose(a, b, abs_tol=2e-8) for a, b in zip(db + dw, fd))
    print(json.dumps({"baydin": {"value": baydin(x1, x2), "gradient": baydin_grad},
                      "prince": {"trace": tr, "loss": (f3 - y) ** 2,
                                 "bias_gradient": db, "weight_gradient": dw}},
                     indent=2))


if __name__ == "__main__":
    main()
