"""Bracket the N08 perfect-plasticity limit pressure of one block with vvlib/limit_load.py.

Example (the deck's block, about half a minute): python tools/bounds_n08.py --width 4 --height 4
Width and height are the block's half-width and height over the punch half-width. Copy the result
into LIMIT_BOUNDS of vvlib/n08.py, the lower value rounded down and the upper one rounded up.
"""
import argparse

from vvlib import limit_load


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--width', type=float, required=True)
    P.add_argument('--height', type=float, required=True)
    P.add_argument('--n-lower', type=int, default=14, help='cells per punch half-width near the edge, over 2')
    P.add_argument('--n-upper', type=int, default=16)
    P.add_argument('--growth-lower', type=float, default=1.2)
    P.add_argument('--growth-upper', type=float, default=1.15)
    a = P.parse_args(argv)
    lo = limit_load.lower_bound(a.width, a.height, a.n_lower, a.growth_lower)
    hi = limit_load.upper_bound(a.width, a.height, a.n_upper, a.growth_upper)
    print(f'W/a = {a.width:g}, H/a = {a.height:g}: {lo:.4f} <= p/k <= {hi:.4f}')
    return lo, hi


if __name__ == '__main__':
    main()
