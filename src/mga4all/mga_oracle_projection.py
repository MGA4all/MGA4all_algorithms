from dataclasses import dataclass

import numpy as np
import pandas as pd
import pypsa
from scipy.optimize import linprog
from itertools import combinations

from .model_interface_pypsa import (
    add_slack_constraint,
    assign_mga_objective,
    create_mga_model,
    extract_diversified_capacity,
    extract_minimum_feasible_cost,
    match_config_techs_to_model_techs,
    extract_tech_carrier_pairs,
    solve_network,
)
from .utils import (
    alternatives_dict_to_frame,
    normalise_projection_point,
    save_network,
)
from .validate import ORACLEConfig, RandomDirectionsConfig
from .exploration_metrics import _convex_hull

from .mga_random_directions import generate_random_weights


@dataclass
class OuterApproximation:
    A: np.ndarray
    b: np.ndarray

    lb_physical: pd.Series
    ub_physical: pd.Series

    def contains(self, point, tol=1e-8):
        point = np.asarray(point, dtype=float)
        return np.all(self.A @ point <= self.b + tol)


def setup_mga_model(config: ORACLEConfig, network):
    minimum_cost, fixed_cost, full_costs = extract_minimum_feasible_cost(network)
    slack = config.cost_slack
    network_mga, model_mga = create_mga_model(network)
    add_slack_constraint(
        model_mga,
        minimum_cost,
        fixed_cost,
        full_costs,
        slack,
        include_non_expandable=True,
    )
    return (network_mga, model_mga)


def create_target_variables(config: ORACLEConfig, network_mga):
    spatial = config.spatially_explicit
    target_techs = match_config_techs_to_model_techs(config, network_mga)
    deployed_capacity_series_spatial, deployed_capacity_series_aggregate = (
        extract_diversified_capacity(target_techs, network_mga)
    )
    if spatial:
        deployed_capacity_series = deployed_capacity_series_spatial
    else:
        deployed_capacity_series = deployed_capacity_series_aggregate

    return (
        target_techs,
        deployed_capacity_series,
        deployed_capacity_series_aggregate,
        spatial,
    )


def generate_integer_weights(
    deployed_capacity_series: pd.Series, config: ORACLEConfig
) -> pd.DataFrame:
    """Generate targeted weights for each intensified variable using index of deployed_capacity."""
    columns = [
        f"{tech}-{suffix}"
        for tech in deployed_capacity_series.index
        for suffix in ["max", "min"]
    ]
    weights = pd.DataFrame(
        0.0,
        index=deployed_capacity_series.index,
        columns=columns,
    )

    for tech in weights.index:
        for direction in ["min", "max"]:
            if direction == "min":
                weights.loc[tech, f"{tech}-{direction}"] = 1
            elif direction == "max":
                weights.loc[tech, f"{tech}-{direction}"] = -1
    return weights

def generate_integer_weights_grouped(
    deployed_capacity_series: pd.Series,
    groups: pd.Series,
) -> pd.DataFrame:

    categories = groups.unique()

    columns = [
        f"{cat}-{direction}"
        for cat in categories
        for direction in ("max", "min")
    ]

    weights = pd.DataFrame(
        0.0,
        index=deployed_capacity_series.index,
        columns=columns,
    )

    for category in categories:

        members = groups[groups == category].index

        weights.loc[members, f"{category}-min"] = 1.0
        weights.loc[members, f"{category}-max"] = -1.0

    return weights

def update_mga_objective(
    network_mga, model_mga, mga_weights_series, target_techs, spatial
):
    assign_mga_objective(
        network_mga, model_mga, mga_weights_series, target_techs, spatial
    )
    return (network_mga, model_mga)


def initialise_outer_approximation(lb, ub):
    """
    Build H-representation A z <= b of the initial box.
    """

    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)

    n_dim = len(lb)

    A = []
    b = []

    for i in range(n_dim):

        upper = np.zeros(n_dim)
        upper[i] = 1.0

        lower = np.zeros(n_dim)
        lower[i] = -1.0

        A.append(upper)
        b.append(ub[i])

        A.append(lower)
        b.append(-lb[i])

    return np.asarray(A), np.asarray(b)

def generate_pairwise_edge_normals(
    inner_points_norm: np.ndarray,
    tol: float = 1e-10,
):
    """
    Generate outward edge normals of all pairwise projections
    of the inner approximation.

    Returns candidate search directions in R^m.
    """
    points = np.asarray(inner_points_norm, dtype=float)

    n_dim = points.shape[1]

    candidates = []

    for i, j in combinations(range(n_dim), 2):

        projected = points[:, [i, j]]

        # Remove duplicate points
        projected = np.unique(projected, axis=0)

        if len(projected) < 3:
            continue

        hull_points = _convex_hull(projected)

        if len(hull_points) < 3:
            continue

        n_edges = len(hull_points)

        for k in range(n_edges):

            p1 = hull_points[k]
            p2 = hull_points[(k + 1) % n_edges]

            edge = p2 - p1

            edge_length = np.linalg.norm(edge)

            if edge_length <= tol:
                continue

            # Outward normal of counterclockwise polygon
            normal_2d = np.array(
                [edge[1], -edge[0]]
            ) / edge_length

            direction = np.zeros(n_dim)

            direction[i] = normal_2d[0]
            direction[j] = normal_2d[1]

            candidates.append(
                {
                    "pair": (i, j),
                    "direction": direction,
                    "edge": (p1.copy(), p2.copy()),
                }
            )

    return candidates

def compute_support_gap(
    direction: np.ndarray,
    inner_points_norm: np.ndarray,
    outer: OuterApproximation,
    tol: float = 1e-8,
):
    """
    Compute the support gap between inner and outer approximations
    along a given direction.

    All quantities are expressed in normalized [0, 1]^m coordinates.

    Returns
    -------
    gap : float
        Difference between outer and inner support values.
    beta_inner : float
        Support value of the inner approximation.
    beta_outer : float
        Support value of the outer approximation.
    """
    direction = np.asarray(direction, dtype=float)
    inner_points = np.asarray(inner_points_norm, dtype=float)

    n_dim = inner_points.shape[1]

    if direction.shape != (n_dim,):
        raise ValueError("Direction has incorrect dimensionality.")

    # Inner support value
    beta_inner = float(
        np.max(inner_points @ direction)
    )

    # Outer support value: Eq. (10) of Schricker et al.
    result = linprog(
        c=-direction,
        A_ub=outer.A,
        b_ub=outer.b,
        bounds=[(None, None)] * n_dim,
        method="highs",
    )

    if not result.success:
        raise RuntimeError(
            f"Outer support LP failed: {result.message}"
        )

    beta_outer = float(direction @ result.x)

    # Eq. (11)
    gap = beta_outer - beta_inner

    if gap < -tol:
        raise RuntimeError(
            "Negative support gap detected. "
            "The inner approximation may not be contained "
            "in the outer approximation."
        )

    return max(0.0, gap), beta_inner, beta_outer

def rank_projection_gap_directions(
    inner_points_norm: np.ndarray,
    outer: OuterApproximation,
    min_gap: float = 1e-8,
):
    """
    Generate candidate directions from pairwise hull edges,
    calculate their support gaps, and rank them.

    Returns
    -------
    ranked_candidates : list[dict]
        Candidate directions ordered by decreasing support gap.
    """
    candidates = generate_pairwise_edge_normals(
        inner_points_norm
    )

    # Remove duplicate directions
    unique_candidates = []
    seen = set()

    for candidate in candidates:
        direction = candidate["direction"]

        key = tuple(np.round(direction, decimals=10))

        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)

    candidates = unique_candidates

    ranked_candidates = []

    for candidate in candidates:

        gap, beta_inner, beta_outer = compute_support_gap(
            candidate["direction"],
            inner_points_norm,
            outer,
        )

        if gap <= min_gap:
            continue

        ranked_candidates.append(
            {
                **candidate,
                "gap": gap,
                "beta_inner": beta_inner,
                "beta_outer": beta_outer,
            }
        )

    ranked_candidates.sort(
        key=lambda candidate: candidate["gap"],
        reverse=True,
    )

    return ranked_candidates

def projection_direction_to_mga_weights(
    direction: np.ndarray,
    lb: pd.Series,
    ub: pd.Series,
    poi_index_full: pd.Index,
) -> pd.Series:
    """
    Convert a search direction in normalised [0, 1]^m coordinates
    into physical MGA objective weights.

    Parameters
    ----------
    direction : np.ndarray
        Search direction over active geometric dimensions.

    lb, ub : pd.Series
        Physical lower and upper bounds of active PoIs.

    poi_index_full : pd.Index
        Index of all original PoIs, including excluded dimensions.

    Returns
    -------
    pd.Series
        MGA objective weights indexed by the complete PoI set.

        Negative weights correspond to maximisation.
    """

    direction = np.asarray(direction, dtype=float)

    if not lb.index.equals(ub.index):
        raise ValueError("Lower and upper bounds must have identical indices.")

    if direction.shape != (len(lb),):
        raise ValueError(
            "Search direction dimensionality does not match active PoIs."
        )

    if not np.isfinite(direction).all():
        raise ValueError("Search direction contains non-finite values.")

    ranges = ub - lb

    if (ranges <= 0).any():
        raise ValueError("Active PoIs must have positive ranges.")

    # Convert normalised maximisation direction into
    # physical minimisation weights.
    weights_active = -direction / ranges.to_numpy()

    # Scale the objective without changing its optimiser.
    scale = np.max(np.abs(weights_active))

    if scale == 0 or not np.isfinite(scale):
        raise ValueError("Invalid directional objective weights.")

    weights_active = weights_active / scale


    # Restore the complete PoI index.
    weights = pd.Series(
        0.0,
        index=poi_index_full,
        dtype=float,
    )

    weights.loc[lb.index] = weights_active

    return weights


# --- Actual Algorithm ---#


def oracle_projections_algorithm(
    config: ORACLEConfig,
    network_costopt: pypsa.Network,
    delta_convergence: float = 0.08,
    max_iterations: int = 200,
    export_nc: str | bool = False,
):

    mga_alternatives = {}
    mga_spatial_alternatives = {}

    network_mga, model_mga = setup_mga_model(config, network_costopt)
    (
        target_techs,
        deployed_capacity_series,
        deployed_capacity_series_aggregate,
        spatially_explicit,
    ) = create_target_variables(config, network_mga)

    print(
        f"ORACLE projections: spatial={spatially_explicit}, "
        f"initialisation={config.initial_points}, "
        f"PoIs={len(deployed_capacity_series)}"
    )

    mga_spatial_alternatives[0], mga_alternatives[0] = extract_diversified_capacity(
        target_techs, network_costopt
    )
    spatial = spatially_explicit
    initial_points=config.initial_points

    # ------------------------------------------------------------
    # STEP 0. Initialise extreme points via targeted min/max
    # ------------------------------------------------------------

    if spatial and initial_points=='techs':
        groups = extract_tech_carrier_pairs(target_techs, network_mga)
        mga_weights = generate_integer_weights_grouped(deployed_capacity_series, groups)
    elif spatial and initial_points=='all':
        mga_weights = generate_integer_weights(deployed_capacity_series, config)
    elif spatial and initial_points=='auto':
        temp_config = config.model_dump()
        temp_config["alternatives"] = 20
        temp_config["diversified_technologies"] = temp_config.pop(
            "intensified_technologies"
        )
        temp_config = RandomDirectionsConfig.model_validate(temp_config)
        # Pre-compute all randomised weights
        mga_weights = generate_random_weights(
            index=deployed_capacity_series.index,
            alternatives=temp_config.alternatives,
            adaptive=True,
        )
    else:
        mga_weights = generate_integer_weights(
            deployed_capacity_series_aggregate, config
        )

    mga_weights_agnostic = mga_weights.copy()
    mga_weights_agnostic.columns = range(1, len(mga_weights_agnostic.columns) + 1)

    for iteration, weights in mga_weights_agnostic.items():

        network_mga, model_mga = update_mga_objective(
            network_mga, model_mga, weights, target_techs, spatial
        )

        solve_network(network_mga)

        mga_spatial_alternatives[iteration], mga_alternatives[iteration] = (
            extract_diversified_capacity(target_techs, network_mga)
        )

        save_network(export_nc, iteration, network_mga)

    # ------------------------------------------------------------
    # STEP 1. Initialise inner and outer approximations
    # ------------------------------------------------------------

    if spatial:
        points = alternatives_dict_to_frame(mga_spatial_alternatives)
    else:
        points = alternatives_dict_to_frame(mga_alternatives)

    # Initial coordinate bounds from the generated alternatives
    lb_full = points.min(axis=1)
    ub_full = points.max(axis=1)

    ranges_full = ub_full - lb_full

    if not np.isfinite(ranges_full).all():
        raise ValueError("Non-finite variable ranges in initial alternatives.")

    # ------------------------------------------------------------
    # Identify constant dimensions
    # ------------------------------------------------------------

    constant_tol = 1e-8

    active_mask = ranges_full > constant_tol

    constant_variables = ranges_full.index[~active_mask]

    if len(constant_variables) > 0:
        print(
            "Removing constant dimensions from geometric exploration:",
            constant_variables.tolist(),
        )

    # Keep track of the full variable set
    poi_index_full = points.index.copy()

    # Restrict geometric exploration to active dimensions
    points = points.loc[active_mask]

    lb = lb_full.loc[active_mask]
    ub = ub_full.loc[active_mask]

    if len(lb) < 2:
        raise ValueError(
            "Projection-based exploration requires at least "
            "two active dimensions."
        )

    # ------------------------------------------------------------
    # Check whether initial bounds are certified
    # ------------------------------------------------------------

    initial_points_method = config.initial_points

    bounds_certified = (
        initial_points_method == "all"
        or (
            not spatial
            and initial_points_method in ("all", "techs")
        )
    )

    if not bounds_certified:
        print(
            "WARNING: Initial coordinate bounds are not certified. "
            "The outer approximation may exclude feasible solutions."
        )

    # ------------------------------------------------------------
    # Normalise initial points to [0, 1]
    # ------------------------------------------------------------

    inner_points = points.T.to_numpy()

    inner_points_norm = np.array(
        [
            normalise_projection_point(
                p,
                lb.values,
                ub.values,
            )
            for p in inner_points
        ]
    )

    if not np.isfinite(inner_points_norm).all():
        raise ValueError(
            "Non-finite values in normalised initial alternatives."
        )

    # ------------------------------------------------------------
    # Initialise outer approximation
    # ------------------------------------------------------------

    box_tolerance = 1e-4

    lb_norm = -box_tolerance * np.ones(len(lb))
    ub_norm = (1.0 + box_tolerance) * np.ones(len(lb))

    A, b = initialise_outer_approximation(
        lb_norm,
        ub_norm,
    )

    outer = OuterApproximation(
        A=A,
        b=b,
        lb_physical=lb,
        ub_physical=ub,
    )

    print("Number of active dimensions:", len(lb))
    print("Number of initial inner points:", len(inner_points_norm))
    print("Initial bounds certified:", bounds_certified)

    # ------------------------------------------------------------
    # STEP 2. Directional exploration using projection support gaps
    # ------------------------------------------------------------

    # Continue numbering alternatives after initialisation.
    iteration += 1

    # Maximum support gap is used as a provisional convergence
    # criterion until DoE_VESA is implemented in Stage 4.
    max_support_gap = np.inf

    while (
        max_support_gap > delta_convergence
        and iteration <= max_iterations
    ):

        print(f"\nIteration {iteration}")

        # --------------------------------------------------------
        # STEP 2A. Generate and rank candidate search directions
        # --------------------------------------------------------

        ranked_directions = rank_projection_gap_directions(
            inner_points_norm,
            outer,
        )

        if not ranked_directions:
            print(
                "No candidate directions with positive support gaps."
            )
            break

        best_candidate = ranked_directions[0]

        best_direction = best_candidate["direction"]
        max_support_gap = best_candidate["gap"]

        print(
            "Number of candidate directions:",
            len(ranked_directions),
        )

        print(
            "Maximum support gap:",
            max_support_gap,
        )

        print(
            "Selected coordinate pair:",
            best_candidate["pair"],
        )

        # --------------------------------------------------------
        # STEP 2B. Check convergence before another MGA solve
        # --------------------------------------------------------

        if max_support_gap <= delta_convergence:
            print(
                "Maximum support gap below convergence tolerance."
            )
            break

        # --------------------------------------------------------
        # STEP 3. Convert direction to physical MGA weights
        # --------------------------------------------------------

        mga_weights_series = projection_direction_to_mga_weights(
            direction=best_direction,
            lb=lb,
            ub=ub,
            poi_index_full=poi_index_full,
        )

        # --------------------------------------------------------
        # STEP 4. Solve directional MGA optimisation
        # --------------------------------------------------------

        network_mga, model_mga = update_mga_objective(
            network_mga,
            model_mga,
            mga_weights_series,
            target_techs,
            spatial,
        )

        solve_network(network_mga)

        # Extract both spatial and aggregated capacities.
        (
            spatial_alternative,
            aggregate_alternative,
        ) = extract_diversified_capacity(
            target_techs,
            network_mga,
        )

        # Select the coordinates used by the geometric algorithm.
        if spatial:
            z_new_full = spatial_alternative
        else:
            z_new_full = aggregate_alternative

        # Ensure that the returned PoIs match the original ordering.
        if not z_new_full.index.equals(poi_index_full):
            z_new_full = z_new_full.reindex(poi_index_full)

        if z_new_full.isna().any():
            raise ValueError(
                "Directional MGA solution contains missing PoI values."
            )

        # Restrict to active geometric dimensions.
        z_new = z_new_full.loc[lb.index]

        # --------------------------------------------------------
        # STEP 5. Normalise the new feasible point
        # --------------------------------------------------------

        z_new_norm = normalise_projection_point(
            z_new.values,
            lb.values,
            ub.values,
        )

        # --------------------------------------------------------
        # Verify containment in the existing outer approximation
        # --------------------------------------------------------

        if not np.isfinite(z_new_norm).all():
            raise ValueError(
                "Non-finite values in normalised MGA solution."
            )

        violations = outer.A @ z_new_norm - outer.b

        max_violation = float(np.max(violations))

        if max_violation > 1e-6:

            worst_constraint = int(np.argmax(violations))
            n_dim = len(lb)

            if worst_constraint < 2 * n_dim:
                variable_idx = worst_constraint // 2
                constraint_type = (
                    f"initial box, variable={lb.index[variable_idx]}"
                )
            else:
                constraint_type = "supporting halfspace"

            raise RuntimeError(
                f"New MGA solution violates the outer approximation "
                f"at iteration {iteration}. "
                f"Maximum violation: {max_violation:.3e}. "
                f"Constraint: {constraint_type}."
            )
        # --------------------------------------------------------
        # STEP 6. Construct the supporting halfspace
        # --------------------------------------------------------

        # The directional MGA optimisation maximises
        #
        #     best_direction @ z
        #
        # in normalised coordinates.
        #
        # Its optimum defines the supporting halfspace
        #
        #     best_direction @ z <= beta_new

        beta_new = float(
            best_direction @ z_new_norm
        )

        # Verify that the new supporting halfspace
        # contains all previously explored feasible points.

        previous_support = float(
            np.max(inner_points_norm @ best_direction)
        )

        support_tolerance = 1e-4

        support_discrepancy = beta_new - previous_support

        if support_discrepancy < -support_tolerance:
            raise RuntimeError(
                f"Directional MGA solution is worse than an existing "
                f"inner point at iteration {iteration}. "
                f"Support discrepancy: {support_discrepancy:.3e}."
            )
        # --------------------------------------------------------
        # STEP 7. Update inner approximation
        # --------------------------------------------------------

        inner_points_norm = np.vstack(
            [
                inner_points_norm,
                z_new_norm,
            ]
        )

        # --------------------------------------------------------
        # STEP 8. Update outer approximation
        # --------------------------------------------------------

        cut_tolerance = 1e-4
        beta_cut = max(beta_new, previous_support) + cut_tolerance

        outer.A = np.vstack(
            [
                outer.A,
                best_direction,
            ]
        )

        outer.b = np.append(
            outer.b,
            beta_cut,
        )

        # --------------------------------------------------------
        # STEP 9. Geometric consistency checks
        # --------------------------------------------------------

        # Check that the updated outer approximation remains feasible.
        res = linprog(
            c=np.zeros(outer.A.shape[1]),
            A_ub=outer.A,
            b_ub=outer.b,
            bounds=[(None, None)] * outer.A.shape[1],
            method="highs",
        )

        if not res.success:
            raise RuntimeError(
                "Updated outer approximation is infeasible."
            )

        print("Number of outer constraints:", len(outer.b))
        print("Number of inner points:", len(inner_points_norm))

        # --------------------------------------------------------
        # STEP 10. Store MGA alternative
        # --------------------------------------------------------

        mga_spatial_alternatives[iteration] = spatial_alternative

        mga_alternatives[iteration] = aggregate_alternative

        save_network(
            export_nc,
            iteration,
            network_mga,
        )

        iteration += 1

    # ------------------------------------------------------------
    # Convert results to DataFrames
    # ------------------------------------------------------------

    mga_spatial_alternatives = alternatives_dict_to_frame(mga_spatial_alternatives)

    mga_alternatives = alternatives_dict_to_frame(mga_alternatives)

    return mga_spatial_alternatives, mga_alternatives  # , mga_weights
