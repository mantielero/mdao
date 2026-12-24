"""Run-ready GEMSEO workflows and trade-off studies."""

from .multipoint_mdo import (
    MISSION_POINTS,
    APUMultipointDiscipline,
    run_multipoint_mdo,
)
from .off_design import (
    DEFAULT_OFFDESIGN_CASES,
    build_off_design_mda,
    compute_design_anchor,
    mapping_arrays,
    run_off_design_cases,
    verify_jacobians_off_design,
)
from .on_design import (
    DEFAULT_ON_DESIGN_CASES,
    build_on_design_mda_cantera,
    build_on_design_mda_coolprop,
    construir_mda_apu,
    construir_mda_apu_cantera,
    run_on_design_cases,
    save_n2_diagram,
    verify_jacobians_cantera,
    verify_jacobians_coolprop,
)
from .tradeoff import (
    estimate_mass_volume,
    evaluate_apu_point,
    evaluate_rotary_point,
    run_tradeoff_study,
)

__all__ = [
    "APUMultipointDiscipline",
    "DEFAULT_OFFDESIGN_CASES",
    "DEFAULT_ON_DESIGN_CASES",
    "MISSION_POINTS",
    "build_off_design_mda",
    "build_on_design_mda_cantera",
    "build_on_design_mda_coolprop",
    "compute_design_anchor",
    "construir_mda_apu",
    "construir_mda_apu_cantera",
    "estimate_mass_volume",
    "evaluate_apu_point",
    "evaluate_rotary_point",
    "mapping_arrays",
    "run_multipoint_mdo",
    "run_off_design_cases",
    "run_on_design_cases",
    "run_tradeoff_study",
    "save_n2_diagram",
    "verify_jacobians_cantera",
    "verify_jacobians_coolprop",
    "verify_jacobians_off_design",
]
