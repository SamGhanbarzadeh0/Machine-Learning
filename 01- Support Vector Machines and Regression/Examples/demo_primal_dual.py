"""Compare the constrained quadratic primal with its Lagrange dual."""

import sys
from pathlib import Path

source_dir = Path(__file__).resolve().parents[1] / "Code"
if str(source_dir) not in sys.path:
    sys.path.insert(0, str(source_dir))


def plot_panel(parts, offset, function, low, high, title, optimum):
    left, right, top, bottom = 55 + offset, 365 + offset, 60, 320
    parts.append(
        f'<rect x="{left}" y="{top}" width="{right - left}" '
        f'height="{bottom - top}" fill="none" stroke="#444"/>'
    )

    samples = [low + (high - low) * index / 199 for index in range(200)]
    values = [function(sample) for sample in samples]
    min_value = min(min(values), 0)
    max_value = max(values)
    if max_value - min_value < 1e-12:
        max_value += 1

    def x_position(x):
        return left + (x - low) * (right - left) / (high - low)

    def y_position(y):
        return bottom - (y - min_value) * (bottom - top) / (max_value - min_value)

    coordinates = " ".join(
        f"{x_position(x):.2f},{y_position(y):.2f}"
        for x, y in zip(samples, values)
    )
    parts.append(
        f'<polyline points="{coordinates}" fill="none" '
        'stroke="#2563eb" stroke-width="2.5"/>'
    )
    parts.append(
        f'<circle cx="{x_position(optimum):.2f}" '
        f'cy="{y_position(function(optimum)):.2f}" '
        'r="6" fill="#dc2626"/>'
    )
    parts.append(
        f'<text x="{(left + right) // 2}" y="345" text-anchor="middle" '
        f'font-size="12" font-family="Arial">{title}</text>'
    )


def main():
    multiplier = 2.0
    solution = multiplier / 2.0
    primal = solution ** 2
    dual = multiplier - multiplier ** 2 / 4.0
    assert solution >= 1 and abs(primal - dual) < 1e-12
    print(
        f"Primal optimum x={solution}, p*={primal}; "
        f"dual alpha={multiplier}, d*={dual}; gap={primal - dual}"
    )

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="380" '
        'viewBox="0 0 800 380">',
        '<rect width="800" height="380" fill="white"/>',
        '<text x="400" y="25" text-anchor="middle" font-size="19" '
        'font-family="Arial">Primal and dual agree at the constrained optimum</text>',
    ]
    plot_panel(
        parts, 0, lambda x: x * x, -1.2, 3.2,
        "Primal: minimize x² subject to x ≥ 1", 1.0,
    )
    plot_panel(
        parts, 400, lambda a: a - a * a / 4, 0, 5,
        "Dual: maximize α - α²/4 subject to α ≥ 0", 2.0,
    )
    parts.append("</svg>")

    destination = Path(__file__).resolve().parent.parent / "Figures" / "primal_dual.svg"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text("\n".join(parts), encoding="utf-8")
    print("Figure:", destination.name)


if __name__ == "__main__":
    main()
