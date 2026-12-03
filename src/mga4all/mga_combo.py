from itertools import combinations, product

import numpy as np
import pandas as pd
import pypsa

from .direction_similarity_checks import (
    is_different_enough,
    perturb_noise,
    perturb_rank_flip,
)
from .mga_random_directions import generate_random_weights
from .model_interface_pypsa import (
    add_slack_constraint,
    assign_mga_objective,
    create_mga_model,
    extract_diversified_capacity,
    extract_minimum_feasible_cost,
    match_config_techs_to_model_techs,
    solve_network,
)
from .utils import alternatives_dict_to_frame, save_network
from .validate import ComboConfig


def setup_mga_model(config: ComboConfig, network):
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


def create_target_variables(config: ComboConfig, network_mga):
    spatial = config.spatially_explicit
    target_techs = match_config_techs_to_model_techs(config, network_mga)
    deployed_capacity_series_spatial, deployed_capacity_series_aggregate = (
        extract_diversified_capacity(target_techs, network_mga)
    )
    if spatial:
        deployed_capacity_series = deployed_capacity_series_spatial
    else:
        deployed_capacity_series = deployed_capacity_series_aggregate

    return target_techs, deployed_capacity_series, spatial


def generate_sparse_integer_weights(
    index: pd.Index,
    alternatives: int,
    k: int,
) -> pd.DataFrame:

    n = len(index)

    if k < 1:
        raise ValueError("k must be >= 1")

    if k > n:
        raise ValueError(f"k={k} cannot exceed number of variables ({n})")

    candidates = []

    for current_k in range(k, n + 1):

        for selected in combinations(range(n), current_k):
            for signs in product((-1, 1), repeat=current_k):

                w = np.zeros(n, dtype=int)

                for idx, sign in zip(selected, signs):
                    w[idx] = sign

                candidates.append(w)

                if len(candidates) >= alternatives:
                    weights = np.column_stack(candidates)

                    return pd.DataFrame(
                        weights,
                        index=index,
                        columns=range(1, alternatives + 1),
                    )

    raise ValueError(f"Only {len(candidates)} unique weight vectors exist.")


def generate_combined_weights(
    index: pd.Index,
    config: ComboConfig,
    random_share: float,
    minmax_share: float,
    adaptive: bool,
    k_max: int,
) -> pd.DataFrame:
    """
    Combines random weights generated following a 'random-direction' uniform sampling
    and a 'variable min-max' integer sampling in the set [-1, 0, 1].
    The proportion between the two sampling strategies can be customised.
    By default, it's 75% variable min-max and 25% random-directions.
    """
    if random_share < 0 or minmax_share < 0:
        raise ValueError("Shares must be non-negative.")

    if not np.isclose(random_share + minmax_share, 1.0):
        raise ValueError("random_share and minmax_share must sum to 1.")

    n_random = round(config.alternatives * random_share)
    n_minmax = config.alternatives - n_random

    random_weights = generate_random_weights(index, n_random, adaptive=False)
    minmax_weights = generate_sparse_integer_weights(index, n_minmax, k_max)

    combined_weights = pd.concat(
        [minmax_weights, random_weights],
        axis=1,
        ignore_index=True,
    )

    combined_weights.columns = range(1, config.alternatives + 1)

    MAX_NOISE_ATTEMPTS = 50

    if adaptive:
        accepted = {}
        candidate_weights = combined_weights
        accepted[1] = candidate_weights[1]

        for col in candidate_weights.columns[n_minmax + 1 :]:
            weights = candidate_weights[col]

            if is_different_enough(
                weights,
                accepted,
                cosine_threshold=0.97,
                ranking_threshold=0.9,
            ):
                accepted[col] = weights
            else:
                # 1. Ranking perturbation first
                candidate = perturb_rank_flip(weights)
                # 2. Noise perturbation if needed
                attempt = 0
                while (
                    not is_different_enough(candidate, accepted)
                    and attempt < MAX_NOISE_ATTEMPTS
                ):
                    candidate = perturb_noise(
                        candidate, noise_scale=0.03 * (attempt + 1)
                    )
                    attempt += 1
                # Final accepted candidate
                accepted[col] = candidate
        accepted_weights = alternatives_dict_to_frame(accepted)
    else:
        accepted_weights = combined_weights

    return accepted_weights


def update_mga_objective(
    network_mga, model_mga, mga_weights_series, target_techs, spatial
):
    assign_mga_objective(
        network_mga, model_mga, mga_weights_series, target_techs, spatial
    )
    return (network_mga, model_mga)


def combo_algorithm(
    config: ComboConfig,
    network_costopt: pypsa.Network,
    random_share: float = 0.25,
    minmax_share: float = 0.75,
    k_max: int = 2,
    adaptive: bool = False,
    export_nc: str | bool = False,
):
    mga_alternatives = {}
    mga_spatial_alternatives = {}

    network_mga, model_mga = setup_mga_model(config, network_costopt)
    target_techs, deployed_capacity_series, spatially_explicit = (
        create_target_variables(config, network_mga)
    )

    mga_spatial_alternatives[0], mga_alternatives[0] = extract_diversified_capacity(
        target_techs, network_costopt
    )

    # Pre-compute all randomised weights; helps with parallelisation
    mga_weights = generate_combined_weights(
        index=deployed_capacity_series.index,
        config=config,
        random_share=random_share,
        minmax_share=minmax_share,
        adaptive=adaptive,
        k_max=k_max,
    )

    for iteration, weights in mga_weights.items():
        mga_weights_series = weights
        network_mga, model_mga = update_mga_objective(
            network_mga, model_mga, mga_weights_series, target_techs, spatially_explicit
        )
        solve_network(network_mga)

        mga_spatial_alternatives[iteration], mga_alternatives[iteration] = (
            extract_diversified_capacity(target_techs, network_mga)
        )

        save_network(export_nc, iteration, network_mga)

    mga_spatial_alternatives = alternatives_dict_to_frame(mga_spatial_alternatives)
    mga_alternatives = alternatives_dict_to_frame(mga_alternatives)

    return mga_spatial_alternatives, mga_alternatives, mga_weights
