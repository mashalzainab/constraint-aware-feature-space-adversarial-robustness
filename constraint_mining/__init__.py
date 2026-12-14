"""RePAIR Stage I-II: constraint mining and the common catalog schema.

    pipeline.py          runs all six miners and verifies the saved catalogs
    manifest.py          builds the discovery / validation / test manifest
    constraints/         one miner per constraint family
    rtm.py               Relational Template Mining (relational family)
    schema.py            common catalog schema (ConstraintCatalog, ConstraintSpec)
    load_constraints.py  reads saved catalogs (used by the attack)
    io.py                input readers
"""
__version__ = "0.1.0"

from .schema import (Applicability, ConstraintCatalog, ConstraintSpec, DomainSpec,
                     Tolerance, make_constraint_id)
