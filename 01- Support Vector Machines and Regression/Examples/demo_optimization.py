"""Two-variable linear and quadratic programming examples."""

import sys
from pathlib import Path

source_dir = Path(__file__).resolve().parents[1] / "Code"
if str(source_dir) not in sys.path:
    sys.path.insert(0, str(source_dir))

from support_vector_methods import solve_lp_2d, solve_qp_2d


def main():
    f = [-1, -1 / 3]
    A = [[1, 1], [1, 0.25], [1, -1], [-0.25, -1], [-1, -1], [-1, 2]]
    b = [2, 1, 2, 1, -1, 2]
    lp_solution = solve_lp_2d(
        f, A, b, Aeq=[1, 0.25], beq=0.5,
        lb=[-1, -0.5], ub=[1.5, 1.25],
    )
    print("LP:", lp_solution)

    H = [[1, -1], [-1, 2]]
    qp_solution = solve_qp_2d(
        H, [-2, -6], [[1, 1], [-1, 2], [2, 1]], [2, 2, 3], lb=[0, 0]
    )
    print("QP:", qp_solution)


if __name__ == "__main__":
    main()
