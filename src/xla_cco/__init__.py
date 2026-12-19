#!/usr/bin/env python3

"""
xla_cco: pure-JAX collective-coordinate optimization of stealthy
hyperuniform ground states.

Importing this package enables float64 (``jax_enable_x64``) before any
submodule is imported; all computations are float64.

Samuel J. Dawley
11/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- numerics -----
import jax

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]

# ----- project -----
from xla_cco._types import require_float64  # noqa: E402

# soft-core names (analysis.packing here, softcore below) are explicit
# re-exports, listed in __all__ and in tests/unit/test_import.py
from xla_cco.analysis.packing import (  # noqa: E402
    contact_numbers as contact_numbers,
)
from xla_cco.analysis.packing import (  # noqa: E402
    min_pair_distance as min_pair_distance,
)
from xla_cco.analysis.packing import (  # noqa: E402
    packing_fraction_from_distance as packing_fraction_from_distance,
)
from xla_cco.analysis.pairs import (  # noqa: E402
    g2_from_histogram,
    nearest_neighbor_distances,
    pair_distance_histogram,
)
from xla_cco.analysis.structure import (  # noqa: E402
    isotropic_structure_factor,
    structure_factor,
)
from xla_cco.box import Box, cubic_box, wrap_fractional  # noqa: E402
from xla_cco.energy import (  # noqa: E402
    AbstractEnergy,
    StealthyEnergy,
    collective_density,
    make_stealthy_energy,
)
from xla_cco.io.configpack import (  # noqa: E402
    PackedConfig,
    read_configpack,
    stack_fractional,
    write_configpack,
)
from xla_cco.io.tables import write_function_table  # noqa: E402
from xla_cco.kvectors import (  # noqa: E402
    KSet,
    chi_from_count,
    enumerate_kvectors,
    k_outer_from_ka,
    ka_from_chi,
    unit_ball_volume,
)
from xla_cco.minimize import relax  # noqa: E402
from xla_cco.minimize.constraints import (  # noqa: E402
    FixedK,
    constraint_schedule,
    count_at_chi,
    fixed_k_basis,
    shell_ends,
    truncated_energy,
)
from xla_cco.minimize.descent import (  # noqa: E402
    DescentSettings,
    adaptive_descent,
)
from xla_cco.minimize.lbfgs import LBFGSSettings, lbfgs  # noqa: E402
from xla_cco.minimize.result import RelaxResult, Trajectory  # noqa: E402
from xla_cco.minimize.sequential import (  # noqa: E402
    SequentialResult,
    SequentialSettings,
    sequential_relax,
)
from xla_cco.softcore import (  # noqa: E402
    CellListSoftCoreEnergy as CellListSoftCoreEnergy,
)
from xla_cco.softcore import SoftCoreEnergy as SoftCoreEnergy  # noqa: E402
from xla_cco.softcore import SumEnergy as SumEnergy  # noqa: E402
from xla_cco.softcore import (  # noqa: E402
    make_soft_core_energy as make_soft_core_energy,
)
from xla_cco.softcore import (  # noqa: E402
    make_soft_core_stealthy_energy as make_soft_core_stealthy_energy,
)
from xla_cco.softcore import min_image_limit as min_image_limit  # noqa: E402
from xla_cco.softcore import (  # noqa: E402
    packing_fraction_from_sigma as packing_fraction_from_sigma,
)
from xla_cco.softcore import (  # noqa: E402
    sigma_from_packing_fraction as sigma_from_packing_fraction,
)
from xla_cco.softcore import soft_core_pair as soft_core_pair  # noqa: E402

# ============================================================
# PUBLIC API
# ============================================================

__all__ = [
    "AbstractEnergy",
    "Box",
    "CellListSoftCoreEnergy",
    "DescentSettings",
    "FixedK",
    "KSet",
    "LBFGSSettings",
    "PackedConfig",
    "RelaxResult",
    "SequentialResult",
    "SequentialSettings",
    "SoftCoreEnergy",
    "StealthyEnergy",
    "SumEnergy",
    "Trajectory",
    "adaptive_descent",
    "chi_from_count",
    "collective_density",
    "constraint_schedule",
    "contact_numbers",
    "count_at_chi",
    "cubic_box",
    "enumerate_kvectors",
    "fixed_k_basis",
    "g2_from_histogram",
    "isotropic_structure_factor",
    "k_outer_from_ka",
    "ka_from_chi",
    "lbfgs",
    "make_soft_core_energy",
    "make_soft_core_stealthy_energy",
    "make_stealthy_energy",
    "min_image_limit",
    "min_pair_distance",
    "nearest_neighbor_distances",
    "packing_fraction_from_distance",
    "packing_fraction_from_sigma",
    "pair_distance_histogram",
    "read_configpack",
    "relax",
    "require_float64",
    "sequential_relax",
    "shell_ends",
    "sigma_from_packing_fraction",
    "soft_core_pair",
    "stack_fractional",
    "structure_factor",
    "truncated_energy",
    "unit_ball_volume",
    "wrap_fractional",
    "write_configpack",
    "write_function_table",
]
