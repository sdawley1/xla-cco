#!/usr/bin/env python3

"""
Import-time contract tests for the xla_cco package.

Samuel J. Dawley
11/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- numerics -----
import jax
import jax.numpy as jnp
import pytest

# ----- package -----
import xla_cco

# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_API = [
    "AbstractEnergy",
    "Box",
    "DescentSettings",
    "FixedK",
    "KSet",
    "LBFGSSettings",
    "PackedConfig",
    "RelaxResult",
    "SequentialResult",
    "SequentialSettings",
    "StealthyEnergy",
    "Trajectory",
    "adaptive_descent",
    "chi_from_count",
    "collective_density",
    "constraint_schedule",
    "count_at_chi",
    "cubic_box",
    "enumerate_kvectors",
    "fixed_k_basis",
    "g2_from_histogram",
    "isotropic_structure_factor",
    "ka_from_chi",
    "k_outer_from_ka",
    "lbfgs",
    "make_stealthy_energy",
    "nearest_neighbor_distances",
    "pair_distance_histogram",
    "read_configpack",
    "relax",
    "require_float64",
    "sequential_relax",
    "shell_ends",
    "stack_fractional",
    "structure_factor",
    "truncated_energy",
    "unit_ball_volume",
    "wrap_fractional",
    "write_configpack",
    "write_function_table",
    # soft-core packings (Kim and Torquato 2025)
    "CellListSoftCoreEnergy",
    "SoftCoreEnergy",
    "SumEnergy",
    "contact_numbers",
    "make_soft_core_energy",
    "make_soft_core_stealthy_energy",
    "min_image_limit",
    "min_pair_distance",
    "packing_fraction_from_distance",
    "packing_fraction_from_sigma",
    "sigma_from_packing_fraction",
    "soft_core_pair",
]

# ============================================================
# TESTS
# ============================================================


@pytest.mark.critical
def test_x64_enabled_on_import() -> None:
    """Importing the package enables float64 arrays."""
    assert jax.config.jax_enable_x64
    assert jnp.zeros(1).dtype == jnp.float64


@pytest.mark.low
def test_public_api_names() -> None:
    """The package exports exactly the frozen public names."""
    assert sorted(xla_cco.__all__) == sorted(EXPECTED_API)
    for name in EXPECTED_API:
        assert hasattr(xla_cco, name), name
