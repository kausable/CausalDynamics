import random

import numpy as np
import pytest

from causaldynamics import systems


def test_solve_random_systems_integrates_and_returns_matching_names(monkeypatch):
    """Ensure solve_random_systems integrates the selected systems and returns matching names."""
    random.seed(0)
    integrated = []

    def fake_solve(model, num_timesteps, make_trajectory_kwargs):
        integrated.append(model.__class__.__name__)
        return np.zeros((num_timesteps, 3), dtype=np.float32)

    monkeypatch.setattr(systems, "solve_single_system", fake_solve)

    data, names = systems.solve_random_systems(
        num_timesteps=12, num_systems=5, return_system_names=True
    )

    assert data.shape == (12, 5, 3)
    assert names == integrated
    assert len(set(names)) == 5


def test_solve_random_systems_updates_returned_name_on_fallback(monkeypatch):
    """When a sampled system fails to integrate, return the fallback system name that succeeded."""
    random.seed(1)
    monkeypatch.setattr(
        systems, "get_3d_chaotic_system_names", lambda: ["Lorenz", "Rossler"]
    )
    monkeypatch.setattr(random, "sample", lambda pop, k: ["Lorenz"])

    calls = []

    def fake_solve(model, num_timesteps, make_trajectory_kwargs):
        name = model.__class__.__name__
        calls.append(name)
        if name == "Lorenz":
            return None
        return np.ones((num_timesteps, 3), dtype=np.float32)

    monkeypatch.setattr(systems, "solve_single_system", fake_solve)

    data, names = systems.solve_random_systems(
        num_timesteps=8, num_systems=1, return_system_names=True
    )

    assert calls == ["Lorenz", "Rossler"]
    assert names == ["Rossler"]
    assert data.shape == (8, 1, 3)


def test_solve_random_systems_respects_max_retry(monkeypatch):
    """Raise RuntimeError with max_retry count when all fallback attempts fail."""
    random.seed(2)
    monkeypatch.setattr(
        systems, "get_3d_chaotic_system_names", lambda: ["Lorenz", "Rossler"]
    )
    monkeypatch.setattr(systems, "solve_single_system", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match="after 3 attempts"):
        systems.solve_random_systems(num_timesteps=5, num_systems=1, max_retry=3)


def test_solve_random_systems_zero_systems():
    """Handle num_systems=0 without failing tensor permutation."""
    data = systems.solve_random_systems(num_timesteps=10, num_systems=0)
    assert data.shape == (10, 0, 3)

    data, names = systems.solve_random_systems(
        num_timesteps=10, num_systems=0, return_system_names=True
    )
    assert data.shape == (10, 0, 3)
    assert names == []


def test_solve_random_systems_more_systems_than_pool(monkeypatch):
    """Return one matching name per trajectory even when num_systems exceeds pool size."""
    random.seed(3)
    monkeypatch.setattr(
        systems, "get_3d_chaotic_system_names", lambda: ["Lorenz", "Rossler"]
    )
    integrated = []

    def fake_solve(model, num_timesteps, make_trajectory_kwargs):
        integrated.append(model.__class__.__name__)
        return np.zeros((num_timesteps, 3), dtype=np.float32)

    monkeypatch.setattr(systems, "solve_single_system", fake_solve)

    data, names = systems.solve_random_systems(
        num_timesteps=6, num_systems=4, return_system_names=True
    )

    assert data.shape == (6, 4, 3)
    assert len(names) == 4
    assert names == integrated
