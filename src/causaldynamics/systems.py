import inspect
import random
from typing import Union

import dysts.flows as flows
import numpy as np
import torch
from joblib import Parallel, delayed

_DYSTS_3D_CHAOTIC_SYSTEMS = [
    "Lorenz",
    "LorenzBounded",
    "Lorenz84",
    "Rossler",
    "Thomas",
    "ThomasLabyrinth",
    "GlycolyticOscillation",
    "GuckenheimerHolmes",
    "Halvorsen",
    "Chua",
    "MultiChua",
    "Duffing",
    "DoubleGyre",
    "BlinkingRotlet",
    "LidDrivenCavityFlow",
    "BlinkingVortex",
    "InteriorSquirmer",
    "OscillatingFlow",
    "BickleyJet",
    "ArnoldBeltramiChildress",
    "JerkCircuit",
    "ForcedBrusselator",
    "WindmiReduced",
    "MooreSpiegel",
    "CoevolvingPredatorPrey",
    "KawczynskiStrizhak",
    "BelousovZhabotinsky",
    "IsothermalChemical",
    "VallisElNino",
    "RabinovichFabrikant",
    "NoseHoover",
    "Dadras",
    "RikitakeDynamo",
    "PehlivanWei",
    "SprottTorus",
    "SprottJerk",
    "SprottA",
    "SprottB",
    "SprottC",
    "SprottD",
    "SprottE",
    "SprottF",
    "SprottG",
    "SprottH",
    "SprottI",
    "SprottJ",
    "SprottK",
    "SprottL",
    "SprottM",
    "SprottN",
    "SprottO",
    "SprottP",
    "SprottQ",
    "SprottR",
    "SprottS",
    "SprottMore",
    "Arneodo",
    "Coullet",
    "Rucklidge",
    "Sakarya",
    "LiuChen",
    "RayleighBenard",
    "Finance",
    "Bouali2",
    "Bouali",
    "LuChenCheng",
    "LuChen",
    "QiChen",
    "ZhouChen",
    "BurkeShaw",
    "Chen",
    "ChenLee",
    "WangSun",
    "YuWang",
    "YuWang2",
    "SanUmSrisuchinwong",
    "DequanLi",
    "PanXuZhou",
    "Tsucs2",
    "NewtonLiepnik",
    "SaltonSea",
    "ExcitableCell",
    "CaTwoPlus",
    "FluidTrampoline",
    "Aizawa",
    "AnishchenkoAstakhov",
    "ShimizuMorioka",
    "GenesioTesi",
    "AtmosphericRegime",
    "Hadley",
    "ForcedVanDerPol",
    "ForcedFitzHughNagumo",
    "HindmarshRose",
    "Colpitts",
    "Laser",
    "Blasius",
    "TurchinHanski",
    "StickSlipOscillator",
    "HastingsPowell",
    "CellularNeuralNetwork",
    "BeerRNN",
    "Torus",
    "CaTwoPlusQuasiperiodic",
    "ItikBanksTumor",
]


def get_all_chaotic_system_names():
    """
    Get all chaotic system names available in the dysts.flows module.

    This function retrieves all class names from the dysts.flows module that represent
    dynamical systems, excluding base classes and special Python classes.

    Returns
    -------
    list
        A list of strings containing the names of all available chaotic systems
        in the dysts.flows module.
    """
    # Get all classes from the flows module, excluding base classes
    return [
        name
        for name, obj in vars(flows).items()
        if isinstance(obj, type)
        and not name.startswith("__")
        and name not in ["DynSys", "DynSysDelay"]
    ]


def get_all_chaotic_system_names_and_dimensions():
    """
    Get all chaotic system names and their corresponding dimensionality.

    This function retrieves all available chaotic systems from the dysts.flows module
    and determines the dimensionality of each system by solving it for a minimal
    number of timesteps and examining the shape of the resulting trajectory.

    Returns
    -------
    dict
        A dictionary mapping system names (str) to their dimensionality (int).
        Each key is a chaotic system name and each value is the number of
        dimensions in the system's state space.

    Notes
    -----
    The function solves each system for 2 timesteps with 1 node to determine
    the dimensionality, which is extracted from the shape of the resulting tensor.
    """
    dims = {}
    system_names = get_all_chaotic_system_names()
    for name in system_names:
        result = solve_system(2, 1, name)
        dimensionality = result.shape[2]
        dims[name] = dimensionality

    return dims


def solve_single_system(model, num_timesteps, make_trajectory_kwargs):
    """
    Solve a single dynamical system with randomized initial conditions.

    This function creates a copy of the provided model to avoid race conditions
    when running in parallel, randomizes the initial conditions, and generates
    a trajectory for the specified number of timesteps.

    Parameters
    ----------
    model : dysts.flows.DynSys
        The dynamical system model to solve
    num_timesteps : int
        Number of timesteps to simulate
    make_trajectory_kwargs : dict
        Keyword arguments to pass to the make_trajectory method of the system

    Returns
    -------
    numpy.ndarray
        Solution trajectory of the dynamical system
    """
    # Create a copy of the model to avoid race conditions
    model_copy = model.__class__()
    model_copy.ic = model_copy.ic * np.random.random()
    sol = model_copy.make_trajectory(num_timesteps, **make_trajectory_kwargs)

    return sol


def solve_system(
    num_timesteps: int,
    num_systems: int,
    system_name: str,
    make_trajectory_kwargs: dict = {},
) -> torch.Tensor:
    """
    Solve a dynamical system for multiple nodes in parallel.

    This function creates multiple instances of the specified dynamical system,
    each with randomized initial conditions, and generates trajectories for all nodes
    in parallel using joblib.

    Parameters
    ----------
    num_timesteps : int
        Number of timesteps to simulate
    num_systems : int
        Number of systems (separate, uncoupled instances) to simulate
    system_name : str
        Name of the dynamical system class from dysts.flows to use
    make_trajectory_kwargs : dict
        Keyword arguments to pass to the make_trajectory method of the system

    Returns
    -------
    torch.Tensor
        Tensor of shape (num_timesteps, num_systems, num_dimensions) containing
        the solution trajectories for all nodes
    """
    system = getattr(flows, system_name)
    model = system()

    # Use joblib to parallelize the computation
    data = Parallel(n_jobs=-1)(
        delayed(solve_single_system)(
            model, num_timesteps, make_trajectory_kwargs
        )
        for _ in range(num_systems)
    )

    try:
        data = torch.from_numpy(np.array(data)).float()

        # (num_timesteps, num_systems, num_dimensions) -> (num_systems, num_timesteps, num_dimensions)
        data = data.permute(1, 0, 2)

        return data
    except Exception as e:
        print(f"Error solving system {system_name}: {e}. Skipping system.")
        return None


def count_distribution_of_system_by_dimensions():
    """
    Count the distribution of chaotic systems by their dimensions.

    This function retrieves all chaotic system names and their dimensions,
    then counts how many systems exist for each dimension.

    Returns
    -------
    dict
        A dictionary where keys are dimensions (int) and values are the count
        of systems (int) with that dimension, sorted by dimension.
    """
    # Count the number of systems per dimension
    dims = get_all_chaotic_system_names_and_dimensions()
    dimension_counts = {}
    for system, dim in dims.items():
        if dim in dimension_counts:
            dimension_counts[dim] += 1
        else:
            dimension_counts[dim] = 1

    # Sort by dimension
    sorted_counts = dict(sorted(dimension_counts.items()))
    return sorted_counts


def get_3d_chaotic_system_names():
    """
    Get the names of all 3D chaotic systems available in the dysts.flows module.

    Returns
    -------
    list
        A list of strings containing the names of all available 3D chaotic systems
        in the dysts.flows module.
    """
    return _DYSTS_3D_CHAOTIC_SYSTEMS


def solve_random_systems(
    num_timesteps: int,
    num_systems: int,
    make_trajectory_kwargs: dict = {},
    max_retry: int = 10,
    return_system_names: bool = False,
) -> torch.Tensor:
    """
    Solve multiple random chaotic systems for the given number of timesteps and nodes.

    This function randomly selects 3D chaotic systems from the available systems in dysts.flows,
    solves them for the specified number of timesteps, and returns the combined trajectories.
    If a system fails to integrate (particularly SprottJerk), it attempts to use an alternative system.

    Parameters
    ----------
    num_timesteps : int
        Number of timesteps to simulate for each system
    num_systems : int
        Number of systems to simulate
    make_trajectory_kwargs : dict
        kwargs passed on the dysys.make_trajectory. Default is an empty dict.
    max_retry : int
        Maximum number of retries for a system to integrate before raising an exception
    return_system_names : bool
        If True, return a tuple of ``(data, system_names)`` containing both the
        trajectories and the names of the systems actually integrated.

    Returns
    -------
    torch.Tensor or tuple[torch.Tensor, list[str]]
        Tensor of shape (num_timesteps, num_systems, 3) containing
        the solution trajectories for all nodes, or a tuple of
        ``(data, system_names)`` when ``return_system_names=True``.
    """
    if num_systems == 0:
        empty = torch.empty((num_timesteps, 0, 3), dtype=torch.float32)
        if return_system_names:
            return empty, []
        return empty

    systems_dim3 = get_3d_chaotic_system_names()
    # Randomly select N different attractors from systems_dim3
    selected_systems = random.sample(
        systems_dim3, min(num_systems, len(systems_dim3))
    )

    # Create model instances for each selected system
    models = [getattr(flows, system)() for system in selected_systems]

    # Process each model using solve_single_system
    data = []
    used_systems = []
    for i in range(num_systems):
        primary_idx = i % len(selected_systems)
        primary_system = selected_systems[primary_idx]
        used_system = primary_system
        sol = solve_single_system(
            models[primary_idx],
            num_timesteps,
            make_trajectory_kwargs=make_trajectory_kwargs,
        )

        failed_systems = {primary_system} if sol is None else set()
        counter = 0
        while sol is None:
            if counter >= max_retry:
                raise RuntimeError(
                    f"Failed to integrate system {primary_system} after {max_retry} attempts."
                )
            candidates = [s for s in systems_dim3 if s not in failed_systems]
            if not candidates:
                candidates = [s for s in systems_dim3 if s != primary_system] or list(
                    systems_dim3
                )
            used_system = random.choice(candidates)
            alternative_model = getattr(flows, used_system)()
            sol = solve_single_system(
                alternative_model,
                num_timesteps,
                make_trajectory_kwargs=make_trajectory_kwargs,
            )
            if sol is None:
                failed_systems.add(used_system)
            counter += 1

        data.append(sol)
        used_systems.append(used_system)

    data = torch.from_numpy(np.array(data)).float()
    data = data.permute(1, 0, 2)

    if return_system_names:
        return data, used_systems
    else:
        return data


def get_adjacency_matrix_from_jac(dyn_sys: Union[str, flows.DynSys]):
    """
    Extract the adjacency matrix from the Jacobian of a dynamical system.

    The adjacency matrix represents the structure of interactions between variables
    in the dynamical system. A value of 1 at position (i,j) indicates that variable j
    affects the evolution of variable i.

    Parameters
    ----------
    dyn_sys : str or dysts.flows.DynSys
        The dynamical system class name (as string) or instance with a _jac method.
        If _jac is None or not present, the function returns None.

    Returns
    -------
    numpy.ndarray or None
        Binary adjacency matrix where 1 indicates a non-zero entry in the Jacobian.
        Returns None if the dynamical system doesn't have a _jac method.

    Notes
    -----
    The function evaluates the Jacobian at a default point (1.1, 1.2, 1.3, t=0) with
    all system parameters set to 1. This is sufficient to determine the structural
    connectivity of the system.
    """
    if isinstance(dyn_sys, str):
        dyn_sys = getattr(flows, dyn_sys)

    # Check if the dynamical system has a Jacobian method
    if not hasattr(dyn_sys, "_jac") or dyn_sys._jac is None:
        return None

    # First 4 parameters are x, y, z, t with values 1.1, 1.2, 1.3, 0
    # All remaining parameters are set to 1
    args = [1.1, 1.2, 1.3, 0] + [1] * (
        len(inspect.signature(dyn_sys._jac).parameters) - 4
    )
    jac = np.array(dyn_sys._jac(*args))

    # Create binary adjacency matrix (1 where Jacobian is non-zero)
    adj_mat = np.zeros_like(jac, dtype=int)
    adj_mat[jac != 0] = 1

    return adj_mat


def drive_sin(
    num_timesteps,
    num_nodes,
    node_dim,
    max_num_periods=10,
    amplitude_range=(-1, 1),
    device=None,
):
    """
    Generate time series data with sinusoidal dynamics.

    This function creates synthetic time series data where each node follows sinusoidal
    patterns with randomly generated parameters. Each node can have multiple dimensions,
    and each dimension will have its own unique sinusoidal pattern with different
    amplitude, phase shift, and frequency.

    The sinusoidal pattern follows the formula: amplitude * sin(t + phase_shift),
    where t varies from 0 to a randomly chosen maximum time value for each node and dimension.

    Parameters
    ----------
    num_timesteps : int
        Number of time steps to generate.
    num_nodes : int
        Number of nodes in the system.
    node_dim : int
        Dimension of each node. Each dimension will have its own sinusoidal pattern.
    max_num_periods : int, optional
        Maximum number of periods to include in the time series, default is 10.
        This controls the maximum frequency of the sinusoidal patterns.
    amplitude_range : tuple, optional
        Range of magnitudes for the sinusoidal patterns, default is (-1, 1).
    device : torch.device, optional
        Device to place the generated tensors on. If None, uses the default device.

    Returns
    -------
    torch.Tensor
        Generated time series data with shape (time, num_nodes, node_dim).
        Each node-dimension combination follows a unique sinusoidal pattern.

    Notes
    -----
    - Amplitudes are randomly sampled from a uniform distribution in [-1, 1]
    - Phase shifts are randomly sampled from a uniform distribution in [0, 2π]
    - The maximum time value for each node-dimension is randomly sampled, resulting
      in different frequencies for different node-dimensions
    """
    with torch.no_grad():
        amplitude = (amplitude_range[1] - amplitude_range[0]) * torch.rand(
            (num_nodes, node_dim), device=device
        ) + amplitude_range[
            0
        ]  # random uniform in [amplitude_range[0], amplitude_range[1]]
        phase_shift = (
            2 * np.pi * torch.rand((num_nodes, node_dim), device=device)
        )  # random uniform in [0, 2π]
        data = torch.zeros((num_timesteps, num_nodes, node_dim), device=device)

        if num_nodes > 0:
            max_time = (
                max_num_periods
                * 2
                * torch.rand((num_nodes, node_dim), device=device)
            )  # random uniform in [0, 10*2π]
            time_points = torch.from_numpy(
                np.linspace(0, max_time.numpy(), num_timesteps)
            )
            for i, t in enumerate(time_points):
                data[i, :, :] = amplitude * torch.sin(t + phase_shift)

        return data


def drive_linear(
    num_timesteps,
    num_nodes,
    node_dim,
    m_range=(-1, 1),
    b_range=(-1, 1),
    device=None,
):
    """
    Generate time series data with linear dynamics.

    This function creates synthetic time series data where each node follows a linear
    pattern with randomly generated parameters. Each node can have multiple dimensions,
    and each dimension will have its own unique linear pattern with different
    slope (m) and intercept (b).

    The linear pattern follows the formula: y = m*t + b, where t varies from 0 to a
    randomly chosen maximum time value for each node and dimension.

    Parameters
    ----------
    num_timesteps : int
        Number of time steps to generate.
    num_nodes : int
        Number of nodes in the system.
    node_dim : int
        Dimension of each node. Each dimension will have its own linear pattern.
    m_range : tuple, optional
        Range of slopes for the linear patterns, default is (-1, 1).
    b_range : tuple, optional
        Range of intercepts for the linear patterns, default is (-1, 1).
    device : torch.device, optional
        Device to place the generated tensors on. If None, uses the default device.

    Returns
    -------
    torch.Tensor
        Generated time series data with shape (time, num_nodes, node_dim).
        Each node-dimension combination follows a unique linear pattern.

    Notes
    -----
    - Slopes (m) are randomly sampled from a uniform distribution in [-1, 1]
    - Intercepts (b) are randomly sampled from a uniform distribution in [-1, 1]
    - The maximum time value for each node-dimension is randomly sampled from [0, 1],
      resulting in different rates of change for different node-dimensions
    """
    with torch.no_grad():
        m = (m_range[1] - m_range[0]) * torch.rand(
            (num_nodes, node_dim), device=device
        ) + m_range[
            0
        ]  # random uniform in [m_range[0], m_range[1]]
        b = (b_range[1] - b_range[0]) * torch.rand(
            (num_nodes, node_dim), device=device
        ) + b_range[
            0
        ]  # random uniform in [b_range[0], b_range[1]]
        data = torch.zeros((num_timesteps, num_nodes, node_dim), device=device)

        if num_nodes > 0:
            max_time = torch.rand(
                (num_nodes, node_dim), device=device
            )  # random uniform in [0, 1]
            time_points = np.linspace(0, max_time.numpy(), num_timesteps)
            for i, t in enumerate(time_points):
                data[i, :, :] = m * t + b

        return data
