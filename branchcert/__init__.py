"""BranchCert: anytime-valid verdicts for the rounds of self-improving programs.

A round scores candidates and the parent on a fixed set of tasks and returns ACCEPT for a named candidate, NONE BETTER,
or UNDECIDED. `sigma_certificate` is BranchCert-Sigma, `sigma_history_certificate` is BranchCert-Sigma+H, and
`ExactPlanner` runs the exact certificate `exact_certificate` as BranchCert-E.
"""

from .exact import (
    Acquisition,
    AcquisitionFailure,
    Cell,
    Certificate,
    ExactPlanner,
    completion_probability,
    exact_certificate,
    parent_first_exact,
)
from .history import (
    ResidualFinitePopulationTotal,
    TaskPrediction,
    chain_predictions,
    sigma_history_certificate,
    uninformed_prediction,
)
from .sigma import (
    BETTING_FRACTIONS,
    FinitePopulationTotal,
    full_table_budget,
    qualifying,
    requirements,
    sigma_certificate,
)

__all__ = [
    "BETTING_FRACTIONS",
    "Acquisition",
    "AcquisitionFailure",
    "Cell",
    "Certificate",
    "ExactPlanner",
    "FinitePopulationTotal",
    "ResidualFinitePopulationTotal",
    "TaskPrediction",
    "chain_predictions",
    "completion_probability",
    "exact_certificate",
    "full_table_budget",
    "parent_first_exact",
    "qualifying",
    "requirements",
    "sigma_certificate",
    "sigma_history_certificate",
    "uninformed_prediction",
]
