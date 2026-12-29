"""复核第 2 章圆盘、热方程、共轭梯度、方腔流、谱元、频谱及切片。Python 标准库。"""

from pathlib import Path as _Path
_src = _Path(__file__).resolve().parent
_exp = _src.parents[1]

from pathlib import Path
import math
from fractions import Fraction as F
import json


def disk():
    # deal.II step-6 首轮。积分中除去公共的 pi。
    edges = (4*20+8)//2
    vertices = 1+edges-20
    nodes = vertices+edges+20
    assert (20*9, edges, vertices, nodes, nodes-16) == (180, 44, 25, 89, 73)
    r = F(1, 2)
    assert r/2-r/40 == F(19, 80)
    energy = (r**4/20 + 1-r**4)/8
    # 用显式温度积分。外环 (1-r²)/4，内芯在界面温度上再加 (r0²-r²)/80。
    heat = (1-r*r)**2/8 + r*r*(1-r*r)/4 + r**4/160
    assert heat == energy == F(301, 2560)
    print("step-6", nodes, nodes-16, "energy/pi", energy)


def heat_mode():
    # FNC，例 11.2.2。在同样的步长和模态上代入三种放大因子。
    z = -4 * 100**2 * F(15, 100) / 2400
    assert z == F(-5, 2)
    assert (1+z)**2 == F(9, 4) and (1-z)**(-2) == F(4, 49)
    print("heat, two steps", math.exp(2*z), float((1+z)**2), float((1-z)**(-2)))


def measurement():
    # deal.II v9.6.2 examples/step-14/doc/results.dox，按印出的点值复核。
    reference = F("0.0334473")
    rows = [("0.0334083", "3.69111e-05"), ("0.033431", "1.54218e-05"),
            ("0.0334406", "6.28359e-06")]
    for cycle,(raw,err) in enumerate(rows,5):
        revised = F(raw)+F(err)
        print("step-14", cycle, float(revised), float(reference-revised))
        assert abs(reference-revised) < abs(reference-F("0.0334444"))


def cg():
    # Shewchuk，式 4，图 30。用有理数核对共轭性和误差能量。
    def dot(a, b):
        return sum(i*j for i,j in zip(a, b))
    def plus(a, c, b):
        return tuple(i+c*j for i,j in zip(a, b))
    def A(v):
        a,b = v
        return 3*a+2*b, 2*a+6*b
    b = (F(2),F(-8))
    sol = (F(2),F(-2))
    x = (F(-2),F(-2))
    r = p = plus(b,-1,A(x))
    for alpha in [F(13,75), F(75,182)]:
        q = A(p)
        assert dot(r,r)/dot(p,q) == alpha
        y = plus(x,alpha,p)
        s = plus(r,-alpha,q)
        assert dot(s,p) == 0 and s == plus(b,-1,A(y))
        old = plus(x,-1,sol)
        err = plus(y,-1,sol)
        assert dot(old,A(old)) == dot(err,A(err)) + alpha**2*dot(p,q)
        p = plus(s,dot(s,s)/dot(r,r),p)
        assert dot(p,q) == 0
        print("CG",alpha,y,s)
        x,r = y,s
    assert x == sol


def cavity():
    # 原始轨迹由 ch02_numerics/gmres/check_cavity_gmres.py 生成。
    record = json.loads((_exp / "ch02_numerics/gmres/cavity-gmres.json").read_text("utf8"))
    print("cavity05", record["norm_b"] * record["target"])
    for m,expected,projections in [(5,78,231),(20,50,475),(40,37,703)]:
        run = record["runs"][f"float64-m{m}"]
        steps = run["steps"]
        n = next(j["step"] for j in steps if j["true_relative"] <= record["target"])
        assert n == expected
        whole, tail = divmod(n,m)
        dots = (whole*m*(m+1) + tail*(tail+1))//2
        assert dots == sum(t["inner"] for t in steps[:n]) == projections == run["mgs_dot_products"]
        assert (m+1)*record["matrix_size"]*8 == run["basis_bytes"]
        print("GMRES",m,n,dots,run["basis_bytes"])
    trace = record["runs"]["float32-m20"]["steps"]
    first = next(row for row in trace if row["small_relative"] <= record["target"])
    assert (first["step"],first["inner"]) == (55,15)
    assert 383 < first["true_relative"]/record["target"] < 384
    print("first false acceptance",first)
    last = trace[-1]
    assert last["step"] == 100 and last["small_relative"] < record["target"] < last["true_relative"]/300
    print("cavity05",last)


if __name__ == "__main__":
    disk()
    heat_mode()
    measurement()
    cg()
    cavity()
    # NekRS 时间积分开销表，Taylor–Green 初场，Liu 等 §5.3。
    for cost, dt in [(F(259,1000),F(25,100000)), (F(503,1000),F(1,1000))]:
        print("per physical unit", cost/dt, float(cost/dt*54/3600))
    assert 1j/8*(-1j) == 1/8 and 1j/8*(127j) == -127/8
    n, b, length = 5,1,32
    assert length**(3*(n-b)//2) == 2**30
    assert length**(n+b)*8 == 8*1024**3
