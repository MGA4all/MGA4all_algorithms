"""
MIT License

Copyright (c) 2025 HThawley
Original code sourced from: MH-MGA (https://github.com/HThawley/MH-MGA)

Modified by Francesco Lombardi, 2026
Changes:
- Updated the functions to handle inputs in the format required by MGA4all project
- Updated some of the function descriptions
- Introduced additional metrics that are used for ORACLE
- Created higher-level function that combines all metrics into a single dataframe
- Created plotting functionalities to display the 2D convex hull projections of VESA

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

"""

import math
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog

###
# Condensed metrics DataFrame--------------------
###


def exploration_metrics_progression(points, lb, ub):
    """
    Calculates diversity metrics as a progression over a set of MGA alternatives

    Parameters
    ----------
    points : pd.DataFrame
        Rows are decision variables and columns are MGA alternatives.
    lb : pd.Series
        Lower bound for each decision variable.
    ub : pd.Series
        Upper bound for each decision variable.
    """

    metrics_df = (
        pd.DataFrame(index=points.columns, columns=["Shannon", "VESA"])
        .astype(float)
        .fillna(0)
    )

    for alt in metrics_df.index:
        metrics_df.loc[alt, "Shannon"] = mean_of_shannon_of_projections(
            points.iloc[:, 0 : alt + 1], lb=lb, ub=ub
        )

        metrics_df.loc[alt, "VESA"] = volume_estimation_by_shadow_addition(
            points.iloc[:, 0 : alt + 1]
        )

    return metrics_df


###
# Shannon Index ----------------------------------
###


def mean_of_shannon_of_projections(points, lb, ub):
    """
    Mean Shannon index across each decision variable
    of a set of MGA alternatives.

    Parameters
    ----------
    points : pd.DataFrame
        Rows are decision variables and columns are MGA alternatives.
    lb : pd.Series
        Lower bound for each decision variable.
    ub : pd.Series
        Upper bound for each decision variable.
    """

    if not points.index.equals(lb.index) or not points.index.equals(ub.index):
        raise ValueError("points, lb, and ub must have identical indices.")

    npoint = points.shape[1]
    ndim = points.shape[0]

    nbin = max(2, int(npoint**0.5))

    acc = 0.0
    counts = np.zeros(nbin, dtype=int)

    for variable in points.index:
        counts[:] = 0

        acc += _shannon_index(
            points.loc[variable],
            lb.loc[variable],
            ub.loc[variable],
            nbin,
            counts,
        )

    acc /= np.log(nbin)
    acc /= ndim

    return acc


def _shannon_index(values, lb, ub, nbin, counts):
    bin_width = (ub - lb) / nbin

    if bin_width == 0:
        return 0.0

    for value in values:
        idx = int((value - lb) / bin_width)

        idx = max(idx, 0)
        idx = min(idx, nbin - 1)

        counts[idx] += 1

    npoint = len(values)

    H = 0.0
    nonzero = 0

    for count in counts:
        if count > 0:
            p = count / npoint
            H -= p * np.log(p)
            nonzero += 1

    # Miller-Madow bias correction
    H += (nonzero - 1) / (2.0 * npoint)

    return H


###
# VESA - Volume Estimation by Shadow Addition --------------
###


def volume_estimation_by_shadow_addition(points):
    """
    Estimate the volume of a set of points using
    Volume Estimation by Shadow Addition (VESA).

    Parameters
    ----------
    points : pd.DataFrame
        Rows are decision variables and columns are MGA alternatives.

    Returns
    -------
    float
        Sum of the convex-hull areas of all 2D projections.
    """
    vesa = 0.0

    variables = points.index

    for k, variable_1 in enumerate(variables):
        for variable_2 in variables[k + 1 :]:
            projection = np.stack(
                (
                    points.loc[variable_1].to_numpy(),
                    points.loc[variable_2].to_numpy(),
                ),
                axis=-1,
            )

            vesa += _convex_hull_area(projection)

    return vesa


def _convex_hull_area(points):
    """
    Calculates the area of the convex hull of a set of 2D points.

    Uses the Monotone Chain (Andrew's) algorithm to find the convex hull vertices,
    and then the Shoelace formula to calculate the area.

    Args:
        points (np.ndarray): A 2D NumPy array of shape (N, 2) representing
                             the N points, where each row is [x, y].

    Returns:
        float: The area of the convex hull. Returns 0.0 if there are fewer than 3 unique points.
    """
    hull_points = _convex_hull(points)

    if len(hull_points) < 3:
        return 0.0

    return _shoelace_area(hull_points, len(hull_points))


def _convex_hull(points):
    n = points.shape[0]

    indices = np.argsort(points[:, 0])
    points = points[indices]

    i = 0
    while i < n:
        j = i

        while j < n and points[j, 0] == points[i, 0]:
            j += 1

        if j - i > 1:
            slice_to_sort = points[i:j]
            indices = np.argsort(slice_to_sort[:, 1])
            points[i:j] = slice_to_sort[indices]

        i = j

    hull_points = np.empty((2 * n, 2), dtype=points.dtype)
    hull_idx = 0

    for p in points:
        while (
            hull_idx >= 2
            and _cross_product(
                hull_points[hull_idx - 2],
                hull_points[hull_idx - 1],
                p,
            )
            <= 0
        ):
            hull_idx -= 1

        hull_points[hull_idx] = p
        hull_idx += 1

    t = hull_idx + 1

    for p in points[n - 2 :: -1]:
        while (
            hull_idx >= t
            and _cross_product(
                hull_points[hull_idx - 2],
                hull_points[hull_idx - 1],
                p,
            )
            <= 0
        ):
            hull_idx -= 1

        hull_points[hull_idx] = p
        hull_idx += 1

    hull_points = hull_points[:hull_idx]

    if len(hull_points) > 1 and np.array_equal(hull_points[0], hull_points[-1]):
        hull_points = hull_points[:-1]

    return hull_points


def _cross_product(p1, p2, p3):
    """
    Calculates the 2D cross product (z-component) of vectors p1p2 and p1p3.
    This determines the orientation of the triplet (p1, p2, p3).
    A positive value means a counter-clockwise turn (left turn).
    A negative value means a clockwise turn (right turn).
    A zero value means the points are collinear.
    """
    return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])


def _shoelace_area(points_buffered, num_points):
    """
    Calculates the area of a polygon given its vertices using the Shoelace formula.
    The points must be ordered (e.g., clockwise or counter-clockwise).
    """
    area = 0.0
    for i in range(num_points):
        j = (i + 1) % num_points
        area += points_buffered[i, 0] * points_buffered[j, 1]
        area -= points_buffered[j, 0] * points_buffered[i, 1]
    return abs(area) / 2.0


###
# Additional metrics mostly used in ORACLE
###


def outer_support_value(
    direction: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
):
    """
    Calculate the support value of a polytope A @ z <= b
    along a given direction.
    """
    direction = np.asarray(direction, dtype=float)

    result = linprog(
        c=-direction,
        A_ub=A,
        b_ub=b,
        bounds=[(None, None)] * len(direction),
        method="highs",
    )

    if not result.success:
        raise RuntimeError(f"Outer support LP failed: {result.message}")

    return float(direction @ result.x), result.x


def clip_polygon_halfspace(
    polygon: np.ndarray,
    normal: np.ndarray,
    rhs: float,
    tol: float = 1e-10,
):
    """
    Clip a convex 2D polygon against:

        normal @ x <= rhs

    using Sutherland-Hodgman clipping.
    """
    polygon = np.asarray(polygon, dtype=float)

    if len(polygon) == 0:
        return polygon

    clipped = []

    for k in range(len(polygon)):
        p1 = polygon[k]
        p2 = polygon[(k + 1) % len(polygon)]

        d1 = normal @ p1 - rhs
        d2 = normal @ p2 - rhs

        inside1 = d1 <= 0.0
        inside2 = d2 <= 0.0

        if inside1:
            clipped.append(p1)

        if inside1 != inside2:
            denominator = d1 - d2

            if abs(denominator) > 1e-14:
                t = d1 / denominator
                intersection = p1 + t * (p2 - p1)
                clipped.append(intersection)

    if not clipped:
        return np.empty((0, 2))

    return np.asarray(clipped)


def calculate_projection_coverage(
    inner_points_norm,
    A,
    b,
    poi_index,
):
    """
    Calculate inner and conservative outer projection areas
    for every coordinate pair.

    Returns
    -------
    pd.DataFrame
        One row per coordinate pair.
    """
    points = np.asarray(inner_points_norm, dtype=float)

    n_dim = points.shape[1]

    records = []

    for i, j in combinations(range(n_dim), 2):

        projected = np.unique(
            points[:, [i, j]],
            axis=0,
        )

        # Inner polygon
        hull = _convex_hull(projected)

        area_inner = _convex_hull_area(projected)

        # Candidate 2D support directions
        directions = [
            np.array([1.0, 0.0]),
            np.array([-1.0, 0.0]),
            np.array([0.0, 1.0]),
            np.array([0.0, -1.0]),
        ]

        if len(hull) >= 3:
            for k in range(len(hull)):
                edge = hull[(k + 1) % len(hull)] - hull[k]

                length = np.linalg.norm(edge)

                if length <= 1e-10:
                    continue

                normal = np.array([edge[1], -edge[0]]) / length

                directions.append(normal)

        # Coordinate bounds of the outer approximation.
        # These are obtained through support LPs.
        supports = []

        for normal_2d in directions:

            direction = np.zeros(n_dim)
            direction[i] = normal_2d[0]
            direction[j] = normal_2d[1]

            beta, _ = outer_support_value(
                direction,
                A,
                b,
            )

            supports.append(beta)

        # Construct bounding rectangle.
        x_max = supports[0]
        x_min = -supports[1]
        y_max = supports[2]
        y_min = -supports[3]

        polygon = np.array(
            [
                [x_min, y_min],
                [x_max, y_min],
                [x_max, y_max],
                [x_min, y_max],
            ]
        )

        # Clip against remaining support halfspaces.
        for normal, beta in zip(
            directions[4:],
            supports[4:],
        ):
            polygon = clip_polygon_halfspace(
                polygon,
                normal,
                beta,
            )

            if len(polygon) == 0:
                raise RuntimeError("Outer projection polygon became empty.")

        if len(polygon) >= 3:
            area_outer = _shoelace_area(
                polygon,
                len(polygon),
            )
        else:
            area_outer = 0.0

        coverage = area_inner / area_outer if area_outer > 1e-12 else np.nan

        records.append(
            {
                "poi_i": poi_index[i],
                "poi_j": poi_index[j],
                "area_inner": area_inner,
                "area_outer": area_outer,
                "coverage": coverage,
                "n_inner_vertices": len(hull),
            }
        )

    return pd.DataFrame(records)


def calculate_doe_vesa(coverage_df: pd.DataFrame):
    """
    Calculate the VESA-based degree of exploration.
    """
    area_inner = coverage_df["area_inner"].sum()
    area_outer = coverage_df["area_outer"].sum()

    if area_outer <= 0:
        raise ValueError("Total outer projection area must be positive.")

    return float(area_inner / area_outer)


###
# Plotting 2D convex hulls estimated via VESA --------------
###


def plot_vesa_projections(
    points,
    ncols=4,
    figsize_per_panel=(4, 3.5),
    show_points=True,
    fill_hulls=True,
):
    """
    Plot the convex hull of every pairwise projection of MGA alternatives.

    Parameters
    ----------
    points : pd.DataFrame
        Rows are decision variables (technologies) and columns are MGA
        alternatives.
    ncols : int, default=4
        Number of subplot columns.
    figsize_per_panel : tuple, default=(4, 3.5)
        Width and height per subplot, in inches.
    show_points : bool, default=True
        Whether to display the original alternatives.
    fill_hulls : bool, default=True
        Whether to fill the convex hull polygons.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : np.ndarray
        Array of subplot axes, including any hidden unused axes.
    """
    variables = points.index.tolist()
    pairs = list(combinations(variables, 2))

    if not pairs:
        raise ValueError("At least two decision variables are required.")

    n_panels = len(pairs)
    nrows = math.ceil(n_panels / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(
            figsize_per_panel[0] * ncols,
            figsize_per_panel[1] * nrows,
        ),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    for ax, (var1, var2) in zip(axes_flat, pairs):
        # Shape: (number of alternatives, 2)
        projection = points.loc[[var1, var2]].to_numpy().T

        # Calculate the convex hull.
        hull = _convex_hull(projection)

        if len(hull) >= 3:
            # Close the polygon for plotting.
            closed_hull = np.vstack([hull, hull[0]])

            if fill_hulls:
                ax.fill(
                    closed_hull[:, 0],
                    closed_hull[:, 1],
                    alpha=0.2,
                )

            ax.plot(
                closed_hull[:, 0],
                closed_hull[:, 1],
                linewidth=1.5,
            )

        elif len(hull) > 0:
            # Handle degenerate projections.
            ax.plot(hull[:, 0], hull[:, 1], linewidth=1.5)

        if show_points:
            ax.scatter(
                projection[:, 0],
                projection[:, 1],
                s=12,
                alpha=0.5,
            )

        ax.set_xlabel(str(var1))
        ax.set_ylabel(str(var2))
        ax.grid(True, alpha=0.25)

    # Hide unused panels in the final row.
    for ax in axes_flat[n_panels:]:
        ax.set_visible(False)

    fig.suptitle("Pairwise MGA projections", y=1.01)
    fig.tight_layout()

    return fig, axes


def plot_vesa_projections_multiple(
    datasets,
    ncols=4,
    figsize_per_panel=(4, 3.5),
    colors=None,
    point_size=12,
    point_alpha=0.5,
):
    """
    Plot overlapping convex hulls and alternatives for multiple MGA datasets.

    Parameters
    ----------
    datasets : dict[str, pd.DataFrame]
        Dictionary mapping dataset labels to DataFrames. Each DataFrame
        has decision variables as rows and MGA alternatives as columns.
        All datasets must contain the same decision variables.
    ncols : int, default=4
        Number of subplot columns.
    figsize_per_panel : tuple, default=(4, 3.5)
        Width and height per subplot, in inches.
    colors : dict[str, str] or None, default=None
        Mapping of dataset labels to Matplotlib colours. If None, colours
        are assigned automatically.
    point_size : float, default=12
        Marker size for alternatives.
    point_alpha : float, default=0.5
        Transparency of the alternative markers.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : np.ndarray
        Array of subplot axes, including hidden unused axes.
    """
    if not datasets:
        raise ValueError("At least one dataset is required.")

    labels = list(datasets)
    variables = datasets[labels[0]].index.tolist()

    if len(variables) < 2:
        raise ValueError("At least two decision variables are required.")

    for label, df in datasets.items():
        if not df.index.is_unique:
            raise ValueError(f"Dataset {label!r} contains duplicate variable names.")
        if set(df.index) != set(variables):
            raise ValueError(f"Dataset {label!r} has different decision variables.")

    # Default colours from Matplotlib's categorical colour cycle.
    if colors is None:
        cmap = plt.get_cmap("tab10")
        colors = {label: cmap(i % 10) for i, label in enumerate(labels)}
    else:
        missing = set(labels) - set(colors)
        if missing:
            raise ValueError(f"Missing colours for datasets: {missing}")

    pairs = list(combinations(variables, 2))
    n_panels = len(pairs)
    nrows = math.ceil(n_panels / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(
            figsize_per_panel[0] * ncols,
            figsize_per_panel[1] * nrows,
        ),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    for ax, (var1, var2) in zip(axes_flat, pairs):
        for label, df in datasets.items():
            # Shape: (number of alternatives, 2)
            projection = df.loc[[var1, var2]].to_numpy().T
            color = colors[label]

            # Plot alternatives.
            ax.scatter(
                projection[:, 0],
                projection[:, 1],
                s=point_size,
                alpha=point_alpha,
                color=color,
                label=label,
            )

            # Calculate and plot the convex hull.
            hull = _convex_hull(projection)

            if len(hull) >= 3:
                closed_hull = np.vstack([hull, hull[0]])

                ax.plot(
                    closed_hull[:, 0],
                    closed_hull[:, 1],
                    color=color,
                    linewidth=1.8,
                )
            elif len(hull) > 0:
                ax.plot(
                    hull[:, 0],
                    hull[:, 1],
                    color=color,
                    linewidth=1.8,
                )

        ax.set_xlabel(str(var1))
        ax.set_ylabel(str(var2))
        ax.grid(True, alpha=0.25)

    # Hide unused panels.
    for ax in axes_flat[n_panels:]:
        ax.set_visible(False)

    # One shared legend for the entire figure.
    handles, legend_labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(labels),
    )

    fig.suptitle("Pairwise MGA projections", y=1.04)
    fig.tight_layout()

    return fig, axes
