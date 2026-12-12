"""Write static classification and regression figures as SVG."""

from html import escape
from pathlib import Path


def _begin(width, height, title):
    heading = escape(title)
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{heading}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="27" font-family="Arial" '
        f'font-size="18" text-anchor="middle">{heading}</text>',
    ]


def _axes(parts, width, height, xlim, ylim):
    left, right, top, bottom = 58, width - 18, 43, height - 47

    def x_position(x):
        return left + (x - xlim[0]) * (right - left) / (xlim[1] - xlim[0])

    def y_position(y):
        return bottom - (y - ylim[0]) * (bottom - top) / (ylim[1] - ylim[0])

    parts.append(
        f'<rect x="{left}" y="{top}" width="{right-left}" '
        f'height="{bottom-top}" fill="none" stroke="#555"/>'
    )
    for tick in range(6):
        x = xlim[0] + (xlim[1] - xlim[0]) * tick / 5
        y = ylim[0] + (ylim[1] - ylim[0]) * tick / 5
        parts.append(
            f'<text x="{x_position(x):.1f}" y="{bottom + 18}" '
            f'text-anchor="middle" font-size="11" fill="#555">{x:.1f}</text>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y_position(y) + 4:.1f}" '
            f'text-anchor="end" font-size="11" fill="#555">{y:.1f}</text>'
        )
    return x_position, y_position


def _contour(parts, grid, xs, ys, xp, yp, level, color, width, dashed=False):
    """Interpolate level crossings along the edges of each grid cell."""
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            corners = [
                (xs[i], ys[j], grid[j][i]),
                (xs[i + 1], ys[j], grid[j][i + 1]),
                (xs[i + 1], ys[j + 1], grid[j + 1][i + 1]),
                (xs[i], ys[j + 1], grid[j + 1][i]),
            ]
            crossings = []
            for edge in range(4):
                xa, ya, za = corners[edge]
                xb, yb, zb = corners[(edge + 1) % 4]
                if (za - level) * (zb - level) < 0 and za != zb:
                    fraction = (level - za) / (zb - za)
                    crossings.append((
                        xp(xa + (xb - xa) * fraction),
                        yp(ya + (yb - ya) * fraction),
                    ))

            for index in range(0, len(crossings) - 1, 2):
                start, end = crossings[index], crossings[index + 1]
                dash = ' stroke-dasharray="6,4"' if dashed else ""
                parts.append(
                    f'<line x1="{start[0]:.2f}" y1="{start[1]:.2f}" '
                    f'x2="{end[0]:.2f}" y2="{end[1]:.2f}" '
                    f'stroke="{color}" stroke-width="{width}"{dash}/>'
                )


def classification_svg(path, model, X, y, title="", grid_size=85):
    """Plot binary labels, support vectors and contours f(x)=0, ±1."""
    if len(X) != len(y) or not X or any(len(sample) != 2 for sample in X):
        raise ValueError("Nonempty paired observations in 2D are required.")
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2.")

    width, height = 760, 510
    x_values = [sample[0] for sample in X]
    y_values = [sample[1] for sample in X]
    x_padding = max(0.4, (max(x_values) - min(x_values)) * 0.12)
    y_padding = max(0.4, (max(y_values) - min(y_values)) * 0.12)
    xlim = (min(x_values) - x_padding, max(x_values) + x_padding)
    ylim = (min(y_values) - y_padding, max(y_values) + y_padding)

    parts = _begin(width, height, title)
    xp, yp = _axes(parts, width, height, xlim, ylim)
    xs = [xlim[0] + (xlim[1] - xlim[0]) * i / (grid_size - 1)
          for i in range(grid_size)]
    ys = [ylim[0] + (ylim[1] - ylim[0]) * i / (grid_size - 1)
          for i in range(grid_size)]
    grid = [model.decision_function([(x, y) for x in xs]) for y in ys]

    _contour(parts, grid, xs, ys, xp, yp, 0.0, "#232323", 2.5)
    for level in (-1.0, 1.0):
        _contour(parts, grid, xs, ys, xp, yp, level, "#888888", 1.1, True)

    for sample, label in zip(X, y):
        color = "#2563eb" if label == model.classes_[0] else "#dc2626"
        parts.append(
            f'<circle cx="{xp(sample[0]):.2f}" cy="{yp(sample[1]):.2f}" '
            f'r="4.1" fill="{color}" stroke="white" stroke-width="0.6"/>'
        )
    for sample in model.support_vectors_:
        parts.append(
            f'<circle cx="{xp(sample[0]):.2f}" cy="{yp(sample[1]):.2f}" '
            'r="7" fill="none" stroke="#16803d" stroke-width="1.5"/>'
        )

    parts.append(
        '<text x="62" y="500" font-family="Arial" font-size="12" '
        'fill="#555">Blue / red: classes; green outlines: support vectors; '
        'gray dashed: functional margins f(x)=+/-1</text>'
    )
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def regression_svg(path, X, y, Xtest, pred, title="SVR regression"):
    if not X or not Xtest or any(len(sample) != 1 for sample in (*X, *Xtest)):
        raise ValueError("Expected nonempty univariate regression inputs.")
    if len(X) != len(y) or len(Xtest) != len(pred):
        raise ValueError("Sample and target counts must match.")

    width, height = 760, 510
    all_x = [sample[0] for sample in X] + [sample[0] for sample in Xtest]
    all_y = list(y) + list(pred)
    x_padding = max(0.2, (max(all_x) - min(all_x)) * 0.08)
    y_padding = max(0.2, (max(all_y) - min(all_y)) * 0.15)
    xlim = (min(all_x) - x_padding, max(all_x) + x_padding)
    ylim = (min(all_y) - y_padding, max(all_y) + y_padding)

    parts = _begin(width, height, title)
    xp, yp = _axes(parts, width, height, xlim, ylim)
    for sample, value in zip(X, y):
        parts.append(
            f'<circle cx="{xp(sample[0]):.2f}" cy="{yp(value):.2f}" '
            'r="3.5" fill="#2563eb"/>'
        )

    coordinates = " ".join(
        f"{xp(sample[0]):.2f},{yp(value):.2f}"
        for sample, value in sorted(zip(Xtest, pred))
    )
    parts.append(
        f'<polyline points="{coordinates}" fill="none" '
        'stroke="#dc2626" stroke-width="2.5"/>'
    )
    parts.append(
        '<text x="62" y="500" font-family="Arial" font-size="12" '
        'fill="#555">Blue: observations; red: epsilon-SVR prediction</text>'
    )
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")
