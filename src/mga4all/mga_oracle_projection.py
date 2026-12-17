from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import pypsa
from scipy.optimize import linprog

from .exploration_metrics import (
    _convex_hull,
    calculate_doe_vesa,
    calculate_projection_coverage,
)
from .mga_random_directions import generate_random_weights
from .model_interface_pypsa import (
    add_slack_constraint,
    assign_mga_objective,
    create_mga_model,
    extract_capacity_bounds,
    extract_diversified_capacity,
    extract_minimum_feasible_cost,
    extract_tech_carrier_pairs,
    match_config_techs_to_model_techs,
    solve_network,
)
from .utils import (
    alternatives_dict_to_frame,
    normalise_projection_point,
    save_network,
)
from .validate import ORACLEConfig, RandomDirectionsConfig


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
        f"{cat}-{direction}" for cat in categories for direction in ("max", "min")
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
    Generate candidate search directions from all pairwise
    projections of the inner approximation.

    Handles:
        - Rank 2: polygon outward edge normals
        - Rank 1: segment tangent and perpendicular directions
        - Rank 0: positive and negative coordinate directions

    Returns
    -------
    candidates : list[dict]
        Each candidate contains:
            pair: coordinate indices (i, j)
            direction: search direction in R^m
            edge: optional pair of 2D endpoints
    """

    points = np.asarray(inner_points_norm, dtype=float)

    if points.ndim != 2:
        raise ValueError("Expected a two-dimensional array.")

    if not np.isfinite(points).all():
        raise ValueError("Inner points contain non-finite values.")

    n_dim = points.shape[1]

    if n_dim < 2:
        raise ValueError("At least two dimensions are required.")

    candidates = []

    for i, j in combinations(range(n_dim), 2):

        projected = np.unique(
            points[:, [i, j]],
            axis=0,
        )

        # Treat projections with negligible observed variation
        # in both coordinates as effectively rank zero.
        geom_tol = 1e-4

        coordinate_ranges = np.ptp(projected, axis=0)

        if np.max(coordinate_ranges) <= geom_tol:
            rank = 0
        else:
            centered = projected - projected.mean(axis=0)

            rank = np.linalg.matrix_rank(
                centered,
                tol=tol,
            )

        # Determine the affine dimension of the projection.
        centered = projected - projected.mean(axis=0)

        rank = np.linalg.matrix_rank(
            centered,
            tol=tol,
        )

        directions_2d = []

        # --------------------------------------------------------
        # CASE 0: Single point
        # --------------------------------------------------------

        if rank == 0:

            directions_2d = [
                np.array([1.0, 0.0]),
                np.array([-1.0, 0.0]),
                np.array([0.0, 1.0]),
                np.array([0.0, -1.0]),
            ]

        # --------------------------------------------------------
        # CASE 1: Line segment
        # --------------------------------------------------------

        elif rank == 1:

            # Find the two farthest points along the line.
            _, _, vh = np.linalg.svd(
                centered,
                full_matrices=False,
            )

            tangent = vh[0]

            tangent /= np.linalg.norm(tangent)

            normal = np.array([-tangent[1], tangent[0]])

            directions_2d = [
                tangent,
                -tangent,
                normal,
                -normal,
            ]

        # --------------------------------------------------------
        # CASE 2: Two-dimensional polygon
        # --------------------------------------------------------

        else:

            hull_points = _convex_hull(projected)

            n_edges = len(hull_points)

            for k in range(n_edges):

                p1 = hull_points[k]
                p2 = hull_points[(k + 1) % n_edges]

                edge = p2 - p1

                edge_length = np.linalg.norm(edge)

                if edge_length <= tol:
                    continue

                # Outward normal of counterclockwise polygon.
                normal = (
                    np.array(
                        [edge[1], -edge[0]],
                        dtype=float,
                    )
                    / edge_length
                )

                directions_2d.append(normal)

        # --------------------------------------------------------
        # Lift directions into full-dimensional space
        # --------------------------------------------------------

        for normal_2d in directions_2d:

            direction = np.zeros(n_dim)

            direction[i] = normal_2d[0]
            direction[j] = normal_2d[1]

            candidates.append(
                {
                    "pair": (i, j),
                    "direction": direction,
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
    beta_inner = float(np.max(inner_points @ direction))

    # Outer support value: Eq. (10) of Schricker et al.
    result = linprog(
        c=-direction,
        A_ub=outer.A,
        b_ub=outer.b,
        bounds=[(None, None)] * n_dim,
        method="highs",
    )

    if not result.success:
        raise RuntimeError(f"Outer support LP failed: {result.message}")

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
    Generate permanent coordinate directions and pairwise
    edge normals, calculate their support gaps, and rank them.
    """

    n_dim = inner_points_norm.shape[1]

    candidates = []

    # ------------------------------------------------------------
    # 1. Generate permanent coordinate directions FIRST
    # ------------------------------------------------------------

    for i in range(n_dim):
        for sign in (1.0, -1.0):

            direction = np.zeros(n_dim)
            direction[i] = sign

            candidates.append(
                {
                    "pair": None,
                    "direction": direction,
                    "type": "coordinate",
                    "coordinate": i,
                }
            )

    # ------------------------------------------------------------
    # 2. Generate pairwise edge normals SECOND
    # ------------------------------------------------------------

    candidates.extend(generate_pairwise_edge_normals(inner_points_norm))

    if not candidates:
        raise RuntimeError("No projection search directions could be generated.")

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
        raise ValueError("Search direction dimensionality does not match active PoIs.")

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
    initial_points = config.initial_points

    # ------------------------------------------------------------
    # STEP 0. Initialise extreme points via targeted min/max
    # ------------------------------------------------------------

    if spatial and initial_points == "techs":
        groups = extract_tech_carrier_pairs(target_techs, network_mga)
        mga_weights = generate_integer_weights_grouped(deployed_capacity_series, groups)
    elif spatial and initial_points == "all":
        mga_weights = generate_integer_weights(deployed_capacity_series, config)
    elif spatial and initial_points == "auto":

        bounds_spatial, _ = extract_capacity_bounds(
            network_mga,
            config,
        )

        bounds_spatial = bounds_spatial.reindex(deployed_capacity_series.index)

        if not np.isfinite(bounds_spatial[["lb", "ub"]].to_numpy(dtype=float)).all():
            raise ValueError(
                "Spatial auto initialisation requires finite "
                "physical bounds for all selected PoIs."
            )

        if (bounds_spatial["ub"] < bounds_spatial["lb"]).any():
            raise ValueError(
                "Physical upper bounds must be greater than "
                "or equal to physical lower bounds."
            )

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

    # ------------------------------------------------------------
    # Observed bounds from initial MGA alternatives
    # ------------------------------------------------------------

    lb_observed = points.min(axis=1)
    ub_observed = points.max(axis=1)

    ranges_observed = ub_observed - lb_observed

    if not np.isfinite(ranges_observed).all():
        raise ValueError("Non-finite ranges in initial MGA alternatives.")

    poi_index_full = points.index.copy()

    constant_tol = 1e-4

    use_physical_bounds = spatial and initial_points == "auto"

    if use_physical_bounds:

        # Physical bounds were already extracted in Step 0.
        bounds_spatial = bounds_spatial.reindex(poi_index_full)

        lb_physical = bounds_spatial["lb"]
        ub_physical = bounds_spatial["ub"]

        # Check that initial alternatives satisfy physical bounds.
        bounds_tol = 1e-4

        if (lb_observed < lb_physical - bounds_tol).any() or (
            ub_observed > ub_physical + bounds_tol
        ).any():
            raise ValueError(
                "Initial MGA alternatives violate extracted "
                "physical capacity bounds."
            )

        # Remove only dimensions fixed by physical bounds.
        active_mask = (ub_physical - lb_physical) > constant_tol

        # Normalisation: observed ranges where available,
        # physical ranges otherwise.
        lb_normalisation = lb_observed.copy()
        ub_normalisation = ub_observed.copy()

        # Physical and observed ranges
        ranges_physical = ub_physical - lb_physical

        # Minimum observed variability relative to physical range
        relative_range_tol = 1e-3

        # Use physical bounds when observed variability is too small
        use_physical_scaling = (ranges_observed <= constant_tol) | (
            ranges_observed < relative_range_tol * ranges_physical
        )

        lb_normalisation.loc[use_physical_scaling] = lb_physical.loc[
            use_physical_scaling
        ]

        ub_normalisation.loc[use_physical_scaling] = ub_physical.loc[
            use_physical_scaling
        ]

        # Outer approximation uses physical bounds.
        lb_outer = lb_physical
        ub_outer = ub_physical

    else:

        # Existing behaviour for all other modes.
        active_mask = ranges_observed > constant_tol

        lb_normalisation = lb_observed
        ub_normalisation = ub_observed

        lb_outer = lb_observed
        ub_outer = ub_observed

    # ------------------------------------------------------------
    # Restrict geometric exploration to active dimensions
    # ------------------------------------------------------------

    constant_variables = poi_index_full[~active_mask]

    if len(constant_variables) > 0:
        print(
            "Removing constant dimensions:",
            constant_variables.tolist(),
        )

    points = points.loc[active_mask]

    lb = lb_normalisation.loc[active_mask]
    ub = ub_normalisation.loc[active_mask]

    lb_outer = lb_outer.loc[active_mask]
    ub_outer = ub_outer.loc[active_mask]

    if len(lb) < 2:
        raise ValueError(
            "Projection-based exploration requires at least " "two active dimensions."
        )

    ranges = ub - lb

    if (ranges <= 0).any():
        raise ValueError("Non-positive normalisation ranges.")
    # ------------------------------------------------------------
    # Check whether initial bounds are certified
    # ------------------------------------------------------------

    bounds_certified = use_physical_bounds or initial_points == "all" or not spatial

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
        raise ValueError("Non-finite values in normalised initial alternatives.")

    # ------------------------------------------------------------
    # Initialise outer approximation
    # ------------------------------------------------------------

    box_tolerance = 1e-4

    lb_norm = ((lb_outer - lb) / ranges).to_numpy() - box_tolerance

    ub_norm = ((ub_outer - lb) / ranges).to_numpy() + box_tolerance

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

    while max_support_gap > delta_convergence and iteration <= max_iterations:

        print(f"\nIteration {iteration}")

        # --------------------------------------------------------
        # STEP 2A. Generate and rank candidate search directions
        # --------------------------------------------------------

        ranked_directions = rank_projection_gap_directions(
            inner_points_norm,
            outer,
        )

        if not ranked_directions:
            print("No candidate directions with positive support gaps.")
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

        if best_candidate["pair"] is None:

            coordinate_idx = best_candidate["coordinate"]

            print(
                "Selected coordinate direction:",
                lb.index[coordinate_idx],
                "max" if best_direction[coordinate_idx] > 0 else "min",
            )

        else:
            print(
                "Selected coordinate pair:",
                best_candidate["pair"],
            )

        # --------------------------------------------------------
        # STEP 2B. Check convergence before another MGA solve
        # --------------------------------------------------------

        if max_support_gap <= delta_convergence:
            print("Maximum support gap below convergence tolerance.")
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
            raise ValueError("Directional MGA solution contains missing PoI values.")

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
        #
        #
        #        # Identify the most violated outer constraint
        #        violations = outer.A @ z_new_norm - outer.b
        #
        #        worst_constraint = int(np.argmax(violations))
        #        max_violation = float(violations[worst_constraint])
        #
        #        n_dim = len(lb)
        #
        #        if max_violation > 1e-6:
        #
        #            if worst_constraint < 2 * n_dim:
        #
        #                variable_idx = worst_constraint // 2
        #                variable = lb.index[variable_idx]
        #
        #                is_upper = worst_constraint % 2 == 0
        #
        #                physical_value = z_new.loc[variable]
        #                physical_lower = lb_outer.loc[variable]
        #                physical_upper = ub_outer.loc[variable]
        #
        #                normalisation_lower = lb.loc[variable]
        #                normalisation_upper = ub.loc[variable]
        #
        #                normalisation_range = (
        #                    normalisation_upper - normalisation_lower
        #                )
        #
        #                print("\n--- OUTER BOX VIOLATION ---")
        #                print("Variable:", variable)
        #                print("Constraint:", "upper" if is_upper else "lower")
        #
        #                print("New physical capacity:", physical_value)
        #                print("Physical lower bound:", physical_lower)
        #                print("Physical upper bound:", physical_upper)
        #
        #                print("Normalisation lower:", normalisation_lower)
        #                print("Normalisation upper:", normalisation_upper)
        #                print("Normalisation range:", normalisation_range)
        #
        #                print(
        #                    "Physical lower violation:",
        #                    max(0.0, physical_lower - physical_value),
        #                )
        #
        #                print(
        #                    "Physical upper violation:",
        #                    max(0.0, physical_value - physical_upper),
        #                )
        #
        #                print(
        #                    "Normalised new capacity:",
        #                    z_new_norm[variable_idx],
        #                )
        #
        #                print(
        #                    "Normalised outer lower:",
        #                    lb_norm[variable_idx],
        #                )
        #
        #                print(
        #                    "Normalised outer upper:",
        #                    ub_norm[variable_idx],
        #                )
        #
        #                print("Maximum normalised violation:", max_violation)
        #
        #        if not np.isfinite(z_new_norm).all():
        #            raise ValueError("Non-finite values in normalised MGA solution.")
        #
        violations = outer.A @ z_new_norm - outer.b

        max_violation = float(np.max(violations))

        if max_violation > 1e-6:

            worst_constraint = int(np.argmax(violations))
            n_dim = len(lb)

            if worst_constraint < 2 * n_dim:
                variable_idx = worst_constraint // 2
                constraint_type = f"initial box, variable={lb.index[variable_idx]}"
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

        beta_new = float(best_direction @ z_new_norm)

        # Verify that the new supporting halfspace
        # contains all previously explored feasible points.

        previous_support = float(np.max(inner_points_norm @ best_direction))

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
            raise RuntimeError("Updated outer approximation is infeasible.")

        print("Number of outer constraints:", len(outer.b))
        print("Number of inner points:", len(inner_points_norm))

        if iteration % 10 == 0:

            coverage_df = calculate_projection_coverage(
                inner_points_norm,
                outer.A,
                outer.b,
                lb.index,
            )

            doe_vesa = calculate_doe_vesa(coverage_df)

            print(f"DoE_VESA: {doe_vesa:.4f}")

            valid_coverage = coverage_df.dropna(subset=["coverage"])

            if not valid_coverage.empty:
                worst_projection = valid_coverage.loc[
                    valid_coverage["coverage"].idxmin()
                ]

                print(
                    "Least explored projection:",
                    worst_projection["poi_i"],
                    "vs",
                    worst_projection["poi_j"],
                    f"(coverage={worst_projection['coverage']:.4f})",
                )

                print(
                    "Inner area:",
                    worst_projection["area_inner"],
                    "Outer area:",
                    worst_projection["area_outer"],
                    "Inner vertices:",
                    worst_projection["n_inner_vertices"],
                )

            # --------------------------------------------------------
            # Diagnostic: singular values of a selected 2D projection
            # --------------------------------------------------------

            poi_i = worst_projection["poi_i"]
            poi_j = worst_projection["poi_j"]

            i = lb.index.get_loc(poi_i)
            j = lb.index.get_loc(poi_j)

            # Extract the 2D projection
            projected = inner_points_norm[:, [i, j]]

            # Centre the points
            centered = projected - projected.mean(axis=0)

            # Calculate singular values
            singular_values = np.linalg.svd(
                centered,
                compute_uv=False,
            )

            s1, s2 = singular_values

            ratio = s2 / s1 if s1 > 0 else 0.0

            print(f"\n--- SVD diagnostic: {poi_i} vs {poi_j} ---")
            print(f"First singular value: {s1:.6e}")
            print(f"Second singular value: {s2:.6e}")
            print(f"Singular value ratio: {ratio:.6e}")
            print(
                f"Affine rank (tol=1e-10): {np.linalg.matrix_rank(centered, tol=1e-10)}"
            )
            print(f"Coordinate ranges: {np.ptp(projected, axis=0)}")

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
