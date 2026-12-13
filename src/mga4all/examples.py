from pathlib import Path

import pandas as pd
import pypsa


def load_from_cache_or_fetch_scigrid_de():
    """Load the scigrid_de PyPSA example network from cache or fetch online."""
    cachefile = Path.home() / ".cache/mga4all/scigrid_de.nc"
    if cachefile.exists():
        network = pypsa.Network()
        network.import_from_netcdf(cachefile)
        return network

    network = pypsa.examples.scigrid_de()
    try:
        cachefile.parent.mkdir(parents=True, exist_ok=True)
        network.export_to_netcdf(cachefile)
    except OSError:  # skip caching if we cannot write to disk for some reason.
        pass
    return network


def create_pypsa_network(num_snapshots=24) -> pypsa.Network:
    """Create a simple PyPSA network."""
    base_network = load_from_cache_or_fetch_scigrid_de()
    example_network = pypsa.Network(
        snapshots=pd.date_range("2025-01-01", periods=num_snapshots, freq="h")
    )

    carriers = ["AC", "transmission", "gas", "solar", "wind", "battery"]
    for car in carriers:
        example_network.add("Carrier", car)

    example_network.add("Bus", "bus1", carrier="AC")
    example_network.add("Bus", "bus2", carrier="AC")

    example_network.add(
        "Line",
        "line",
        carrier="transmission",
        bus0="bus1",
        bus1="bus2",
        type="149-AL1/24-ST1A 10.0",  # Example standard type
        length=50.0,
        s_nom=0,
        s_nom_extendable=True,
        s_nom_max=1000,
        capital_cost=50000,
    )

    # Add a candidate gas generator at bus1
    example_network.add(
        "Generator",
        "OCGT",
        carrier="gas",
        bus="bus1",
        p_nom=0,
        p_nom_extendable=True,
        p_nom_max=1000,
        capital_cost=45000 ,	
        marginal_cost=50,
        efficiency=0.6,
    )

    # Add load at bus2
    example_network.add(
        "Load",
        "demand",
        bus="bus2",
        p_set=base_network.loads_t.p_set.loc[:, "382_220kV"].values[:num_snapshots],
    )

    # Add candidate technologies to be built at either buses
    for bus in example_network.buses.index:
        example_network.add(
            "Generator",
            f"solar_{bus}",
            carrier="solar",
            bus=bus,
            p_nom=0,
            p_nom_extendable=True,
            p_nom_max=1000,
            capital_cost=23000,
            marginal_cost=0.0134,
            p_max_pu=base_network.generators_t.p_max_pu.loc[
                :, "384_220kV Solar"
            ].values[:num_snapshots],
        )

        example_network.add(
            "Generator",
            f"wind_{bus}",
            carrier="wind",
            bus=bus,
            p_nom=0,
            p_nom_extendable=True,
            p_nom_max=1000,
            capital_cost=50000,
            marginal_cost=1.9,
            p_max_pu=base_network.generators_t.p_max_pu.loc[
                :, "457 Wind Onshore"
            ].values[:num_snapshots],
        )

        example_network.add(
            "StorageUnit",
            f"battery_{bus}",
            carrier="battery",
            bus=bus,
            p_nom=0,
            p_nom_extendable=True,
            p_nom_max=300,
            max_hours=5,
            capital_cost=85000,
            marginal_cost=0.01,
            efficiency_store=0.95,
            efficiency_dispatch=0.95,
            cyclic_state_of_charge=False,
        )

    return example_network

def create_medium_pypsa_network(
    num_snapshots=24,
) -> pypsa.Network:
    """Create a 5-bus radial benchmark network."""

    base_network = load_from_cache_or_fetch_scigrid_de()

    network = pypsa.Network(
        snapshots=pd.date_range(
            "2025-01-01",
            periods=num_snapshots,
            freq="h",
        )
    )

    # ------------------------------------------------------------------
    # carriers
    # ------------------------------------------------------------------

    for carrier in [
        "AC",
        "transmission",
        "gas",
        "solar",
        "wind",
        "battery",
    ]:
        network.add("Carrier", carrier)

    # ------------------------------------------------------------------
    # buses
    # ------------------------------------------------------------------

    buses = [
        "bus0",
        "bus1",
        "bus2",
        "bus3",
        "bus4",
        "bus5",
    ]

    for bus in buses:
        network.add(
            "Bus",
            bus,
            carrier="AC",
        )

    # ------------------------------------------------------------------
    # radial topology
    # ------------------------------------------------------------------

    branch_connections = [
        ("bus0", "bus1"),
        ("bus0", "bus2"),
        ("bus0", "bus3"),
        ("bus0", "bus4"),
        ("bus0", "bus5"),
    ]

    for i, (bus0, bus1) in enumerate(branch_connections):

        network.add(
            "Line",
            f"line{i}",
            carrier="transmission",
            bus0=bus0,
            bus1=bus1,
            type="149-AL1/24-ST1A 10.0",
            length=50,
            s_nom=0,
            s_nom_extendable=True,
            s_nom_max=1000,
            capital_cost=50000,
        )

    # ------------------------------------------------------------------
    # Select representative locations from SciGRID
    # ------------------------------------------------------------------

    load_names = (
        base_network.loads.index
        .dropna()
        .unique()
    )

    load_names = list(load_names[:9])

    solar_profiles = [
        g for g in base_network.generators.index
        if "Solar" in g
    ]
    
    wind_profiles = [
        g for g in base_network.generators.index
        if "Wind" in g
    ]
    
    # ------------------------------------------------------------------
    # Assets
    # ------------------------------------------------------------------

    for i, bus in enumerate(buses):

        load_name = load_names[i]

        network.add(
            "Load",
            f"load_{bus}",
            bus=bus,
            p_set=base_network.loads_t.p_set[
                load_name
            ].values[:num_snapshots],
        )

        solar_name = solar_profiles[
            i % len(solar_profiles)
        ]

        wind_name = wind_profiles[
            i % len(wind_profiles)
        ]


        network.add(
            "Generator",
            f"solar_{bus}",
            carrier="solar",
            bus=bus,
            p_nom=0,
            p_nom_extendable=True,
            p_nom_max=1000,
            capital_cost=23000,
            marginal_cost=0.0134,
            p_max_pu=base_network.generators_t.p_max_pu[
                solar_name
            ].values[:num_snapshots],
        )

        network.add(
            "Generator",
            f"wind_{bus}",
            carrier="wind",
            bus=bus,
            p_nom=0,
            p_nom_extendable=True,
            p_nom_max=1000,
            capital_cost=50000,
            marginal_cost=1.9,
            p_max_pu=base_network.generators_t.p_max_pu[
                wind_name
            ].values[:num_snapshots],
        )

        network.add(
            "StorageUnit",
            f"battery_{bus}",
            carrier="battery",
            bus=bus,
            p_nom=0,
            p_nom_extendable=True,
            p_nom_max=300,
            max_hours=5,
            capital_cost=85000,
            marginal_cost=0.01,
            efficiency_store=0.95,
            efficiency_dispatch=0.95,
            cyclic_state_of_charge=False,
        )

        if i in [2,4]:        
            network.add(
                "Generator",
                f"gas_{bus}",
                carrier="gas",
                bus=bus,
                p_nom=0,
                p_nom_extendable=True,
                p_nom_max=1000,
                capital_cost=45000 ,	
                marginal_cost=50,
            )
        else:
            pass

    return network
