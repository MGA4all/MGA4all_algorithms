from copy import deepcopy

import pandas as pd

PYPSA_CAPACITY_VARIABLES = {
    "Generator": "p_nom",
    "Link": "p_nom",
    "Process": "p_nom",
    "StorageUnit": "p_nom",
    "Store": "e_nom",
    "Line": "s_nom",
}


def match_config_techs_to_model_techs(config, network):

    if (
        hasattr(config, "intensified_technologies")
        and hasattr(config, "diversified_technologies")
        and len(config.intensified_technologies) != 0
    ):
        intensified_techs = set(config.intensified_technologies)
        diversified_techs = set(config.diversified_technologies)
        config_techs = intensified_techs | diversified_techs
    elif (
        hasattr(config, "intensified_technologies")
        and len(config.intensified_technologies) != 0
        and not hasattr(config, "diversified_technologies")
    ):
        intensified_techs = set(config.intensified_technologies)
        config_techs = intensified_techs
        diversified_techs = None
    else:
        intensified_techs = None
        diversified_techs = set(config.diversified_technologies)
        config_techs = diversified_techs

    diversified_model_techs = {}
    intensified_model_techs = {}

    for component in network.components:
        df = component.static

        if "carrier" not in df.columns:
            continue

        carriers_present = set(df["carrier"].dropna().astype(str))
        if diversified_techs is not None:
            matched_diversified = sorted(
                t for t in diversified_techs if t in carriers_present
            )
        else:
            matched_diversified = None
        if matched_diversified:
            diversified_model_techs[component.name] = matched_diversified

        if intensified_techs is not None:
            matched_intensified = sorted(
                t for t in intensified_techs if t in carriers_present
            )
            if matched_intensified:
                intensified_model_techs[component.name] = matched_intensified

    flat_intensified = [
        item for sublist in list(intensified_model_techs.values()) for item in sublist
    ]
    flat_diversified = [
        item for sublist in list(diversified_model_techs.values()) for item in sublist
    ]
    flat = flat_diversified + flat_intensified

    print(f"Technologies {sorted(config_techs - set(flat))} not found in the model")

    if intensified_techs is not None and diversified_techs is not None:
        model_techs = {
            "intensified": intensified_model_techs,
            "diversified": diversified_model_techs,
        }
    elif intensified_techs is not None and diversified_techs is None:
        model_techs = intensified_model_techs
    else:
        model_techs = diversified_model_techs

    return model_techs


def extract_capacity_bounds(network, config):
    """
    Extracts the upper and lower bounds of the targeted capacity decision variables
    """
    component_tables = {
        "lb": {
            "Generator": (network.generators, "p_nom_min", "carrier", "bus"),
            "Link": (network.links, "p_nom_min", "carrier", "bus0"),
            "Process": (network.processes, "p_nom_min", "carrier", "bus0"),
            "StorageUnit": (network.storage_units, "p_nom_min", "carrier", "bus"),
            "Store": (network.stores, "e_nom_min", "carrier", "bus"),
            "Line": (network.lines, "s_nom_min", "carrier", "bus0"),
        },
        "ub": {
            "Generator": (network.generators, "p_nom_max", "carrier", "bus"),
            "Link": (network.links, "p_nom_max", "carrier", "bus0"),
            "Process": (network.processes, "p_nom_max", "carrier", "bus0"),
            "StorageUnit": (network.storage_units, "p_nom_max", "carrier", "bus"),
            "Store": (network.stores, "e_nom_max", "carrier", "bus"),
            "Line": (network.lines, "s_nom_max", "carrier", "bus0"),
        },
    }

    target_techs = match_config_techs_to_model_techs(config, network)

    if "intensified" in target_techs:
        target_techs_merged = {}
        for group in target_techs.values():
            for component, technologies in group.items():
                target_techs_merged.setdefault(component, set()).update(technologies)

        target_techs_merged = {
            component: list(technologies)
            for component, technologies in target_techs_merged.items()
        }
    else:
        target_techs_merged = target_techs

    bounds_capacity_assets = {"lb": {}, "ub": {}}
    bounds_capacity_buses = {"lb": {}, "ub": {}}

    for bound in ["lb", "ub"]:
        for component, carriers in target_techs_merged.items():
            df, opt_col, carrier_col, _ = component_tables[bound][component]

            filtered = df[df[carrier_col].isin(carriers)]

            bounds_capacity_assets[bound][component] = filtered[opt_col].to_dict()

            bounds_capacity_buses[bound][component] = (
                filtered.groupby(carrier_col)[opt_col].sum().to_dict()
            )

    ub_capacity_series_spatial = pd.Series(
        {
            k: v
            for inner in bounds_capacity_assets["ub"].values()
            for k, v in inner.items()
        }
    )
    lb_capacity_series_spatial = pd.Series(
        {
            k: v
            for inner in bounds_capacity_assets["lb"].values()
            for k, v in inner.items()
        }
    )
    ub_capacity_series_aggregate = pd.Series(
        {
            k: v
            for inner in bounds_capacity_buses["ub"].values()
            for k, v in inner.items()
        }
    )
    lb_capacity_series_aggregate = pd.Series(
        {
            k: v
            for inner in bounds_capacity_buses["lb"].values()
            for k, v in inner.items()
        }
    )

    bounds_spatial = pd.concat(
        [lb_capacity_series_spatial, ub_capacity_series_spatial], axis=1
    )
    bounds_spatial.columns = ["lb", "ub"]
    bounds_aggregate = pd.concat(
        [lb_capacity_series_aggregate, ub_capacity_series_aggregate], axis=1
    )
    bounds_aggregate.columns = ["lb", "ub"]

    return bounds_spatial, bounds_aggregate


def extract_diversified_capacity(target_techs, network):
    component_tables = {
        "Generator": (network.generators, "p_nom_opt", "carrier", "bus"),
        "Link": (network.links, "p_nom_opt", "carrier", "bus0"),
        "Process": (network.processes, "p_nom_opt", "carrier", "bus0"),
        "StorageUnit": (network.storage_units, "p_nom_opt", "carrier", "bus"),
        "Store": (network.stores, "e_nom_opt", "carrier", "bus"),
        "Line": (network.lines, "s_nom_opt", "carrier", "bus0"),
    }

    if "intensified" in target_techs:
        target_techs = target_techs["diversified"]  # focus on diversity here

    deployed_capacity_assets = {}
    deployed_capacity_buses = {}

    for component, carriers in target_techs.items():
        df, opt_col, carrier_col, _ = component_tables[component]

        filtered = df[df[carrier_col].isin(carriers)]

        deployed_capacity_assets[component] = filtered[opt_col].to_dict()

        deployed_capacity_buses[component] = (
            filtered.groupby(carrier_col)[opt_col].sum().to_dict()
        )

    deployed_capacity_series_spatial = pd.Series(
        {k: v for inner in deployed_capacity_assets.values() for k, v in inner.items()}
    )

    deployed_capacity_series_aggregate = pd.Series(
        {k: v for inner in deployed_capacity_buses.values() for k, v in inner.items()}
    )

    return deployed_capacity_series_spatial, deployed_capacity_series_aggregate


def extract_tech_carrier_pairs(target_techs, network):
    component_tables = {
        "Generator": (network.generators, "carrier"),
        "Link": (network.links, "carrier"),
        "Process": (network.processes, "carrier"),
        "StorageUnit": (network.storage_units, "carrier"),
        "Store": (network.stores, "carrier"),
        "Line": (network.lines, "carrier"),
    }
    matched_assets_buses = {}

    for component, carriers in target_techs.items():
        df, carrier_col = component_tables[component]

        filtered = df[df[carrier_col].isin(carriers)].carrier

        matched_assets_buses[component] = filtered

    matched_assets_buses = pd.Series(
        {k: v for inner in matched_assets_buses.values() for k, v in inner.items()}
    )

    return matched_assets_buses


def extract_intensified_capacity(target_techs, config, network):
    component_tables = {
        "Generator": (network.generators, "p_nom_opt", "carrier", "bus"),
        "Link": (network.links, "p_nom_opt", "carrier", "bus0"),
        "Process": (network.processes, "p_nom_opt", "carrier", "bus0"),
        "StorageUnit": (network.storage_units, "p_nom_opt", "carrier", "bus"),
        "Store": (network.stores, "e_nom_opt", "carrier", "bus"),
        "Line": (network.lines, "s_nom_opt", "carrier", "bus0"),
    }

    if "intensified" in target_techs and (len(target_techs["intensified"]) != 0):
        mapping = {
            k: v
            for k, v in zip(
                config.intensified_technologies,
                config.intensification_coefficient,
            )
        }

        target_techs = target_techs["intensified"]  # focus on intensity here

        deployed_capacity_assets = {}
        deployed_capacity_buses = {}

        for component, carriers in target_techs.items():
            df, _, carrier_col, _ = component_tables[component]

            filtered = df[df[carrier_col].isin(carriers)]

            # spatial=True: asset -> coefficient
            deployed_capacity_assets[component] = {
                asset: mapping[carrier]
                for asset, carrier in filtered[carrier_col].items()
            }

            # spatial=False: carrier -> coefficient
            deployed_capacity_buses[component] = {
                carrier: mapping[carrier] for carrier in filtered[carrier_col].unique()
            }

        deployed_capacity_series_spatial = pd.Series(
            {
                k: v
                for inner in deployed_capacity_assets.values()
                for k, v in inner.items()
            }
        )
        deployed_capacity_series_aggregate = pd.Series(
            {
                k: v
                for inner in deployed_capacity_buses.values()
                for k, v in inner.items()
            }
        )

    else:
        deployed_capacity_series_spatial = 0
        deployed_capacity_series_aggregate = 0

    return deployed_capacity_series_spatial, deployed_capacity_series_aggregate


def extract_minimum_feasible_cost(network):
    cost_optimal_objective = network.objective
    objective_constant = network.objective_constant
    # Full costs include costs of non-expandable assets
    full_costs = network.statistics.capex().sum() + network.statistics.opex().sum()
    return cost_optimal_objective, objective_constant, full_costs


def create_mga_model(network):
    has_objective_constant = "objective_constant" in network.model.variables

    network.model.solver_model = None
    network_mga = network.copy()  # Network object

    model_mga = network_mga.optimize.create_model(
        include_objective_constant=has_objective_constant
    )  # Model object

    return network_mga, model_mga


def add_slack_constraint(
    model_mga,
    cost_optimal_objective,
    objective_constant,
    full_costs,
    slack,
    include_non_expandable=True,
):
    cost_objective = model_mga.objective
    if hasattr(cost_objective, "expression"):
        cost_objective = cost_objective.expression

    has_objective_constant = "objective_constant" in model_mga.variables

    if include_non_expandable:
        delta_cost = full_costs - (cost_optimal_objective + objective_constant)
    else:
        delta_cost = 0

    budget_lhs = cost_objective
    if has_objective_constant:
        # Objective already contains the negative constant contribution.
        budget_rhs = (
            (1 + slack)
            * (
                cost_optimal_objective  # which already subtracted the constant, too
                + objective_constant
                + delta_cost
            )
            - objective_constant
            - delta_cost
        )
    else:
        # Objective contains only the variable-dependent terms.
        budget_rhs = (1 + slack) * (
            cost_optimal_objective  # which hasn't subtracted the constant, so it's large already!
            + delta_cost
        ) - delta_cost

    model_mga.add_constraints(
        budget_lhs <= budget_rhs,
        name="budget",
    )


def convert_linear_weights_into_pypsa(
    network, mga_weights_series, target_techs, spatial=False
):
    pypsa_component_tables = {
        "Generator": network.generators,
        "Link": network.links,
        "Process": network.processes,
        "StorageUnit": network.storage_units,
        "Store": network.stores,
        "Line": network.lines,
    }

    weights = mga_weights_series
    pypsa_weights = {}

    if "intensified" in target_techs:
        merged_target_techs = deepcopy(target_techs["diversified"])

        for component, carriers in target_techs["intensified"].items():
            if component in merged_target_techs:
                # Add only carriers that are not already present
                merged_target_techs[component].extend(
                    carrier
                    for carrier in carriers
                    if carrier not in merged_target_techs[component]
                )
            else:
                merged_target_techs[component] = carriers.copy()
    else:
        merged_target_techs = target_techs

    for component, techs in merged_target_techs.items():
        var = PYPSA_CAPACITY_VARIABLES[component]
        df = pypsa_component_tables[component]

        if spatial:
            coeffs = weights.reindex(df.index).fillna(0.0)

            coeffs.loc[~df["carrier"].isin(techs)] = 0.0

        else:
            coeffs = {}
            for tech in techs:
                if tech not in weights.index:
                    continue
                names = df.index[df["carrier"] == tech]
                coeffs.update({name: weights.loc[tech] for name in names})
            coeffs = pd.Series(coeffs)

        pypsa_weights[component] = {var: coeffs}

    return pypsa_weights


def assign_mga_objective(
    network_mga, model_mga, mga_weights_series, target_techs, spatial=False
):
    weight_dict = convert_linear_weights_into_pypsa(
        network_mga, mga_weights_series, target_techs, spatial
    )

    mga_obj = network_mga.optimize.build_linexpr_from_weights(
        weight_dict,
        model=model_mga,
    )

    model_mga.add_objective(mga_obj, overwrite=True)


def solve_network(network_mga):

    status, condition = network_mga.optimize.solve_model()

    if status != "ok":  # or condition != "optimal":
        raise RuntimeError(
            "MGA optimisation did not terminate optimally: "
            f"status={status}, condition={condition}"
        )

    return status, condition


def extract_oracle_poi_expressions(
    network_mga,
    model_mga,
    mga_weights,
    target_techs,
    spatial,
):
    """
    Build one Linopy expression per PoI.

    Returns
    -------
    dict[str, linopy.LinearExpression]
        Mapping:
            {
                "gas": expression,
                "solar": expression,
                ...
            }
    """

    pois = (
        mga_weights.index
    )  # sorted({tech for carriers in target_techs.values() for tech in carriers})

    poi_expressions = {}

    for poi in pois:

        column = mga_weights.loc[poi].ne(0).idxmax()
        weights = mga_weights[column]

        weight_dict = convert_linear_weights_into_pypsa(
            network=network_mga,
            mga_weights_series=weights,
            target_techs=target_techs,
            spatial=spatial,
        )

        expr = network_mga.optimize.build_linexpr_from_weights(
            weight_dict,
            model=model_mga,
        )

        poi_expressions[poi] = expr.sum()

    return poi_expressions


def build_oracle_projection_problem(
    model_mga,
    poi_expressions,
    zO,
):

    t = model_mga.add_variables(
        lower=0,
        name="oracle_projection_distance",
    )

    r = model_mga.add_variables(
        coords={"point": zO.index},
        name="oracle_residual",
    )

    for poi, expr in poi_expressions.items():

        model_mga.add_constraints(
            zO[poi] - expr == r.loc[poi],
            name=f"oracle_residual_{poi}",
        )

    for poi in zO.index:

        model_mga.add_constraints(
            r.loc[poi] <= t,
            name=f"oracle_residual_upper_{poi}",
        )

        model_mga.add_constraints(
            -r.loc[poi] <= t,
            name=f"oracle_residual_lower_{poi}",
        )

    model_mga.add_objective(
        t,
        overwrite=True,
    )

    return t


def extract_oracle_projection_cut_normal(
    model_mga,
    pois,  # Properties of interest
):
    sigma = {}

    for poi in pois:

        sigma[poi] = model_mga.constraints[f"oracle_residual_{poi}"].dual.item()

    return pd.Series(
        sigma,
        dtype=float,
    )
