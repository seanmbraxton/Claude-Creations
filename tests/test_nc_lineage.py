from fractions import Fraction as F
from math import sqrt, pi, e, gcd
from torus_count.nc_lineage import climb, bands


def test_rational_rests_with_continued_fraction_counts():
    r = climb(F(5, 13))
    assert r["outcome"] == "rest" and r["counts"] == [2, 1, 1, 2]


def test_quadratic_irrationals_turn_inward():
    assert climb((sqrt(5) - 1) / 2)["loop_length"] == 1
    assert climb(sqrt(2) - 1)["loop_length"] == 1
    assert climb(sqrt(3) - 1)["loop_length"] == 2
    assert climb(sqrt(7) - 2)["loop_length"] == 4


def test_pi_and_e_go_onward():
    assert climb(pi - 3, depth=12)["outcome"] == "onward"
    assert climb(e - 2, depth=12)["outcome"] == "onward"


def test_butterfly_has_q_bands_for_odd_q():
    for p, q in [(1, 3), (2, 5), (3, 7), (4, 9)]:
        assert gcd(p, q) == 1 and len(bands(p, q)) == q
