# constraint_mining/constraints/plausibility_manual_constraints_v2.py
"""Expert-defined PE plausibility checks for EMBER-2018 (v2).

Mirrors the structure of the EMBER v3 manual validator so that both versions
produce the same catalog/report format:

  * two exact Python validators (relational + plausibility),
  * a rule catalog built by AST introspection of those validators,
  * ``evaluate_registered_predicates`` dispatching by (evaluator, rule_code),
  * ``run`` / ``main`` that save one schema-v2 ``plausibility_constraints.json``.

The rule *content* is v2-specific: EMBER v2 does not expose the DOS header,
explicit COFF fields, section entropy extrema, overlay features, PE-warning
features or Authenticode features, so those rules are intentionally absent.
The output catalog describes Python-evaluable rules, not TabularBench AST rules.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ember_features.v2_constants import (
    DIM,
    IDX,
    DIR,
    DIR_ORDER,
    SUBRANGES,
    HIST_RANGE,
    BYTEENTROPY_RANGE,
    LOW_RISK_DIRS,
)

# ============================================================
# Evaluator names (registered in the catalog / dispatcher)
# ============================================================

EVALUATOR_RELATIONAL = "ember_v2_manual_relational"
EVALUATOR_PLAUSIBILITY = "ember_v2_manual_plausibility"

# ============================================================
# Numerical tolerances and thresholds
# ============================================================

PLAUSIBILITY_TOLERANCE = 1e-6
RELATIONAL_TOLERANCE = 1e-3
HISTOGRAM_SUM_TOLERANCE = 1e-2

MIN_DIRECTORY_SIZE = 8.0

MANY_SECTIONS_THRESHOLD = 12.0
MANY_EXECUTABLE_SECTIONS_THRESHOLD = 4.0
ELEVATED_EXECUTABLE_SECTIONS_THRESHOLD = 3.0
MANY_WRITABLE_SECTIONS_THRESHOLD = 5.0
COMPLEX_SECTION_COUNT_THRESHOLD = 8.0

LARGE_IMPORT_DIRECTORY_THRESHOLD = 20992.0
LARGE_IAT_DIRECTORY_THRESHOLD = 8759.0
MODERATE_IAT_DIRECTORY_THRESHOLD = 3343.0
LARGE_TLS_DIRECTORY_THRESHOLD = 512.0
TINY_INITIALIZED_DATA_THRESHOLD = 512.0

SECTION_ENTROPY_HASHED_NNZ_THRESHOLD = 9.0
SECTION_ENTROPY_HASHED_L1_THRESHOLD = 34.0
SECTION_ENTROPY_HASHED_RANGE = slice(*SUBRANGES["section"]["entropy_hashed"])

PLAUSIBILITY_REVIEW_THRESHOLD = 20
PLAUSIBILITY_HIGH_RISK_THRESHOLD = 35

# "Balanced" tier (same semantics and values as the v3 validator).
RELATIONAL_BALANCED_WARNING_THRESHOLD = 2
PLAUSIBILITY_BALANCED_RISK_THRESHOLD = 50
PLAUSIBILITY_BALANCED_FAMILY_THRESHOLD = 3

# General presence flag -> corresponding data directory.
GENERAL_FLAG_DIRECTORY_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("general_has_debug", "DEBUG"),
    ("general_has_relocations", "BASERELOC"),
    ("general_has_resources", "RESOURCE"),
    ("general_has_signature", "SECURITY"),
    ("general_has_tls", "TLS"),
)


# ============================================================
# Relational validator
# ============================================================

def validate_relational_constraints(
    vector: np.ndarray,
    tolerance: float = RELATIONAL_TOLERANCE,
) -> Dict[str, Any]:
    """Validate deterministic relationships available in EMBER v2.

    EMBER v2 does not expose the DOS header, PE identity bytes, explicit COFF
    fields, section entropy extrema, overlay features, warning features, or
    Authenticode features. Those relations are therefore intentionally
    omitted rather than approximated from hashed bins.

    NOTE: every ``add_hard`` / ``add_warning`` call must use a literal code or
    an f-string over ``directory_name`` / ``flag_name`` so that the rule
    catalog can be extracted statically (see ``_extract_rule_codes``).
    """
    x = np.asarray(vector, dtype=np.float64).reshape(-1)
    if x.shape != (DIM,):
        raise ValueError(f"Expected vector shape ({DIM},), got {x.shape}.")

    hard_violations: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    checked_constraints = 0

    def add_hard(code, message, features, values=None):
        hard_violations.append(
            {"code": code, "message": message, "features": features, "values": values or {}}
        )

    def add_warning(code, message, features, values=None):
        warnings.append(
            {"code": code, "message": message, "features": features, "values": values or {}}
        )

    def feature(name: str) -> float:
        return float(x[IDX[name]])

    def directory_values(name: str) -> Tuple[float, float]:
        size_index, va_index = DIR[name]
        return float(x[size_index]), float(x[va_index])

    def directory_present(name: str) -> bool:
        size, va = directory_values(name)
        return size > tolerance or va > tolerance

    # -------------------------------------------------------------
    # 1. Normalized histogram relationships
    # -------------------------------------------------------------

    checked_constraints += 1
    histogram_sum = float(np.sum(x[HIST_RANGE]))
    if not np.isclose(histogram_sum, 1.0, atol=HISTOGRAM_SUM_TOLERANCE, rtol=0.0):
        add_hard(
            code="REL_BYTE_HISTOGRAM_SUM",
            message="The normalized byte histogram must sum approximately to one.",
            features=["histogram"],
            values={"observed_sum": histogram_sum, "expected_sum": 1.0},
        )

    checked_constraints += 1
    byteentropy_sum = float(np.sum(x[BYTEENTROPY_RANGE]))
    if not np.isclose(byteentropy_sum, 1.0, atol=HISTOGRAM_SUM_TOLERANCE, rtol=0.0):
        add_hard(
            code="REL_BYTEENTROPY_HISTOGRAM_SUM",
            message="The normalized byte-entropy histogram must sum approximately to one.",
            features=["byteentropy"],
            values={"observed_sum": byteentropy_sum, "expected_sum": 1.0},
        )

    # -------------------------------------------------------------
    # 2. String summary relationships
    # -------------------------------------------------------------

    numstrings = float(x[SUBRANGES["strings"]["numstrings"][0]])
    avlength = float(x[SUBRANGES["strings"]["avlength"][0]])
    printables = float(x[SUBRANGES["strings"]["printables"][0]])
    printable_distribution = x[slice(*SUBRANGES["strings"]["printabledist"])]
    printable_sum = float(np.sum(printable_distribution))

    checked_constraints += 1
    expected_printable_sum = 1.0 if printables > tolerance else 0.0
    if not np.isclose(
        printable_sum, expected_printable_sum, atol=HISTOGRAM_SUM_TOLERANCE, rtol=0.0
    ):
        add_hard(
            code="REL_PRINTABLE_DISTRIBUTION_SUM",
            message=(
                "The printable-character distribution must sum to one when "
                "printable bytes exist, otherwise zero."
            ),
            features=["strings_printables", "strings_printabledist"],
            values={
                "printables": printables,
                "observed_sum": printable_sum,
                "expected_sum": expected_printable_sum,
            },
        )

    checked_constraints += 1
    expected_avlength = printables / numstrings if numstrings > tolerance else 0.0
    if not np.isclose(avlength, expected_avlength, atol=max(tolerance, 1e-4), rtol=1e-5):
        add_hard(
            code="REL_STRING_AVERAGE_LENGTH",
            message=(
                "Average string length must equal printable-byte count "
                "divided by number of strings."
            ),
            features=["strings_numstrings", "strings_avlength", "strings_printables"],
            values={
                "numstrings": numstrings,
                "avlength": avlength,
                "printables": printables,
                "expected_avlength": expected_avlength,
            },
        )

    checked_constraints += 1
    if numstrings > tolerance and printables + tolerance < 5.0 * numstrings:
        add_hard(
            code="REL_STRING_MINIMUM_LENGTH",
            message=(
                "Each extracted string has length at least five, so printable "
                "bytes cannot be fewer than five times the string count."
            ),
            features=["strings_numstrings", "strings_printables"],
            values={"numstrings": numstrings, "printables": printables},
        )

    # -------------------------------------------------------------
    # 3. General and header size relationships
    # -------------------------------------------------------------

    file_size = feature("file_size")
    virtual_size = feature("general_vsize")
    size_of_headers = feature("header_sizeof_headers")

    checked_constraints += 1
    if file_size <= tolerance:
        add_hard(
            code="REL_NONPOSITIVE_FILE_SIZE",
            message="A processed PE sample must have positive physical file size.",
            features=["file_size"],
            values={"file_size": file_size},
        )

    checked_constraints += 1
    if size_of_headers > file_size + tolerance:
        add_warning(
            code="REL_HEADERS_EXCEED_FILE_SIZE",
            message="SizeOfHeaders exceeds the physical file size.",
            features=["header_sizeof_headers", "file_size"],
            values={"size_of_headers": size_of_headers, "file_size": file_size},
        )

    # -------------------------------------------------------------
    # 4. Section relationships available in v2
    # -------------------------------------------------------------

    section_count = feature("section_n_sections")
    for name in ("section_n_zero_size", "section_n_empty_name", "section_n_rx", "section_n_w"):
        value = feature(name)
        checked_constraints += 1
        if value > section_count + tolerance:
            add_hard(
                code="REL_SECTION_SUBCOUNT_EXCEEDS_TOTAL",
                message=f"{name} cannot exceed the total section count.",
                features=[name, "section_n_sections"],
                values={name: value, "section_n_sections": section_count},
            )

    # -------------------------------------------------------------
    # 5. Data-directory pair consistency
    # -------------------------------------------------------------

    for directory_name in DIR_ORDER:
        size, va = directory_values(directory_name)

        checked_constraints += 1
        if abs(size) <= tolerance and va > tolerance:
            add_warning(
                code=f"REL_DATADIR_{directory_name}_VA_WITHOUT_SIZE",
                message=f"{directory_name} has a positive address but zero size.",
                features=[f"{directory_name}_size", f"{directory_name}_virtual_address"],
                values={"size": size, "virtual_address": va},
            )

        checked_constraints += 1
        if size > tolerance and abs(va) <= tolerance and directory_name not in LOW_RISK_DIRS:
            add_warning(
                code=f"REL_DATADIR_{directory_name}_SIZE_WITHOUT_VA",
                message=f"{directory_name} has positive size but zero address.",
                features=[f"{directory_name}_size", f"{directory_name}_virtual_address"],
                values={"size": size, "virtual_address": va},
            )

        checked_constraints += 1
        if 0 < size < MIN_DIRECTORY_SIZE:
            add_warning(
                code=f"REL_DATADIR_{directory_name}_IMPLAUSIBLY_SMALL",
                message=(
                    f"{directory_name} is present but smaller than the expected "
                    "minimum directory size."
                ),
                features=[f"{directory_name}_size"],
                values={"size": size, "minimum_size": MIN_DIRECTORY_SIZE},
            )

        # In EMBER v2, GeneralFileInfo.vsize is LIEF's virtual size. Address
        # containment is a warning because malformed real-world PEs can violate
        # it, and SECURITY uses a file offset rather than an RVA.
        if (
            directory_name != "SECURITY"
            and size > tolerance
            and va > tolerance
            and virtual_size > tolerance
        ):
            checked_constraints += 1
            if va >= virtual_size or va + size > virtual_size + tolerance:
                add_warning(
                    code=f"REL_DATADIR_{directory_name}_OUTSIDE_VSIZE",
                    message=(
                        f"{directory_name} is not fully contained in the reported "
                        "virtual size."
                    ),
                    features=[
                        f"{directory_name}_size",
                        f"{directory_name}_virtual_address",
                        "general_vsize",
                    ],
                    values={"size": size, "virtual_address": va, "general_vsize": virtual_size},
                )

    # -------------------------------------------------------------
    # 6. Import relationships (counts live in GeneralFileInfo in v2)
    # -------------------------------------------------------------

    import_count = feature("general_num_imports")
    import_lib_block = x[slice(*SUBRANGES["imports"]["libraries_hashed"])]
    import_func_block = x[slice(*SUBRANGES["imports"]["functions_hashed"])]
    import_hash_nnz = int(
        np.count_nonzero(np.abs(import_lib_block) > tolerance)
        + np.count_nonzero(np.abs(import_func_block) > tolerance)
    )

    checked_constraints += 1
    if import_count > tolerance and import_hash_nnz == 0:
        add_hard(
            code="REL_IMPORT_COUNT_WITHOUT_HASHES",
            message="Imported functions are reported but both import hash blocks are empty.",
            features=["general_num_imports", "imports"],
            values={"import_count": import_count, "hash_nnz": import_hash_nnz},
        )

    checked_constraints += 1
    if import_count <= tolerance and np.count_nonzero(np.abs(import_func_block) > tolerance) > 0:
        add_warning(
            code="REL_IMPORT_HASHES_WITHOUT_COUNT",
            message=(
                "Function-import hashes are populated while the imported-function "
                "count is zero."
            ),
            features=["general_num_imports", "imports_functions_hashed"],
            values={"import_count": import_count},
        )

    checked_constraints += 1
    if import_count > tolerance and not directory_present("IMPORT"):
        add_warning(
            code="REL_IMPORTS_WITHOUT_IMPORT_DIRECTORY",
            message="Imported functions are reported while the import directory is absent.",
            features=["general_num_imports", "IMPORT_size", "IMPORT_virtual_address"],
            values={"import_count": import_count},
        )

    # -------------------------------------------------------------
    # 7. Export relationships
    # -------------------------------------------------------------

    export_count = feature("general_num_exports")
    export_block = x[slice(*SUBRANGES["exports"]["exports_hashed"])]
    export_hash_nnz = int(np.count_nonzero(np.abs(export_block) > tolerance))

    checked_constraints += 1
    if export_count > tolerance and export_hash_nnz == 0:
        add_hard(
            code="REL_EXPORT_COUNT_WITHOUT_HASHES",
            message="Exports are reported but the export hash block is empty.",
            features=["general_num_exports", "exports"],
            values={"export_count": export_count},
        )

    checked_constraints += 1
    if export_count <= tolerance and export_hash_nnz > 0:
        add_warning(
            code="REL_EXPORT_HASHES_WITHOUT_COUNT",
            message="Export hashes are populated while the export count is zero.",
            features=["general_num_exports", "exports"],
            values={"export_count": export_count, "hash_nnz": export_hash_nnz},
        )

    checked_constraints += 1
    if export_count > tolerance and not directory_present("EXPORT"):
        add_warning(
            code="REL_EXPORTS_WITHOUT_EXPORT_DIRECTORY",
            message="Exports are reported while the export directory is absent.",
            features=["general_num_exports", "EXPORT_size", "EXPORT_virtual_address"],
            values={"export_count": export_count},
        )

    # -------------------------------------------------------------
    # 8. General presence flags versus corresponding directories
    # -------------------------------------------------------------

    for flag_name, directory_name in GENERAL_FLAG_DIRECTORY_PAIRS:
        flag = feature(flag_name)
        present = directory_present(directory_name)
        checked_constraints += 1
        if flag >= 0.5 and not present:
            add_warning(
                code=f"REL_{flag_name.upper()}_WITHOUT_DIRECTORY",
                message=(
                    f"{flag_name} is set while the corresponding {directory_name} "
                    "directory is absent."
                ),
                features=[
                    flag_name,
                    f"{directory_name}_size",
                    f"{directory_name}_virtual_address",
                ],
                values={"flag": flag},
            )

    hard_valid = len(hard_violations) == 0
    balanced_valid = hard_valid and len(warnings) <= RELATIONAL_BALANCED_WARNING_THRESHOLD
    strict_valid = hard_valid and len(warnings) == 0

    return {
        "constraint": "relational",
        "valid": hard_valid,
        "balanced_valid": balanced_valid,
        "strict_valid": strict_valid,
        "checked_constraints": checked_constraints,
        "hard_violation_count": len(hard_violations),
        "warning_count": len(warnings),
        "violation_count": len(hard_violations) + len(warnings),
        "hard_violations": hard_violations,
        "warnings": warnings,
    }


# ============================================================
# Plausibility validator
# ============================================================

def validate_plausibility_constraints(
    vector: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate EMBER v2 static plausibility indicators.

    Uses only explicitly represented v2 scalars and aggregate statistics of
    hashed blocks; no semantic meaning is assigned to an individual hashed bin.
    EMBER v2 has no PE-warning features, so the warning-related report fields
    are kept (always empty/zero) purely for format parity with v3.
    """
    x = np.asarray(vector, dtype=np.float64).reshape(-1)
    if x.shape != (DIM,):
        raise ValueError(f"Expected vector shape ({DIM},), got {x.shape}.")

    hard_violations: List[Dict[str, Any]] = []
    risk_indicators: List[Dict[str, Any]] = []
    advisory_indicators: List[Dict[str, Any]] = []
    risk_score = 0
    checked_constraints = 0

    def feature(name: str) -> float:
        return float(x[IDX[name]])

    def directory_size(name: str) -> float:
        return float(x[DIR[name][0]])

    def directory_va(name: str) -> float:
        return float(x[DIR[name][1]])

    def add_hard(code, message, values=None):
        hard_violations.append({"code": code, "message": message, "values": values or {}})

    def add_risk(code, score, message, values=None):
        nonlocal risk_score
        risk_score += score
        risk_indicators.append(
            {"code": code, "score": score, "message": message, "values": values or {}}
        )

    def add_advisory(code, message, values=None):
        advisory_indicators.append({"code": code, "message": message, "values": values or {}})

    # -------------------------------------------------------------
    # Section-layout plausibility
    # -------------------------------------------------------------

    section_count = feature("section_n_sections")
    executable_sections = feature("section_n_rx")
    writable_sections = feature("section_n_w")

    checked_constraints += 1
    if section_count > MANY_SECTIONS_THRESHOLD:
        add_risk(
            "PLAUS_MANY_SECTIONS", 15,
            "The executable contains an unusually large number of sections.",
            {"section_count": section_count},
        )

    checked_constraints += 1
    if executable_sections >= MANY_EXECUTABLE_SECTIONS_THRESHOLD:
        add_risk(
            "PLAUS_MANY_EXECUTABLE_SECTIONS", 20,
            "The executable contains many executable sections.",
            {"executable_sections": executable_sections},
        )
    elif executable_sections >= ELEVATED_EXECUTABLE_SECTIONS_THRESHOLD:
        add_risk(
            "PLAUS_ELEVATED_EXECUTABLE_SECTIONS", 10,
            "The executable contains an elevated number of executable sections.",
            {"executable_sections": executable_sections},
        )

    checked_constraints += 1
    if writable_sections >= MANY_WRITABLE_SECTIONS_THRESHOLD:
        add_risk(
            "PLAUS_MANY_WRITABLE_SECTIONS", 10,
            "The executable contains many writable sections.",
            {"writable_sections": writable_sections},
        )

    checked_constraints += 1
    if section_count >= 5 and writable_sections >= section_count - PLAUSIBILITY_TOLERANCE:
        add_risk(
            "PLAUS_ALL_OR_MOST_SECTIONS_WRITABLE", 10,
            "All or nearly all sections are writable.",
            {"writable_sections": writable_sections, "section_count": section_count},
        )

    # -------------------------------------------------------------
    # Section hashed-feature plausibility (aggregate-only heuristics)
    # -------------------------------------------------------------

    section_entropy_block = x[SECTION_ENTROPY_HASHED_RANGE]
    entropy_nnz = int(np.count_nonzero(np.abs(section_entropy_block) > PLAUSIBILITY_TOLERANCE))
    entropy_l1 = float(np.sum(np.abs(section_entropy_block)))

    checked_constraints += 1
    if entropy_nnz >= SECTION_ENTROPY_HASHED_NNZ_THRESHOLD and executable_sections >= 3:
        add_risk(
            "PLAUS_DENSE_SECTION_ENTROPY_HASH_BLOCK", 15,
            "The section-entropy hash block is dense and accompanied by several "
            "executable sections.",
            {"section_entropy_nnz": entropy_nnz, "executable_sections": executable_sections},
        )

    checked_constraints += 1
    if entropy_l1 >= SECTION_ENTROPY_HASHED_L1_THRESHOLD and executable_sections >= 3:
        add_risk(
            "PLAUS_LARGE_SECTION_ENTROPY_HASH_MASS", 10,
            "The section-entropy hash block has unusually large total magnitude.",
            {"section_entropy_l1": entropy_l1, "executable_sections": executable_sections},
        )

    # -------------------------------------------------------------
    # Import and IAT plausibility
    # -------------------------------------------------------------

    import_count = feature("general_num_imports")
    export_count = feature("general_num_exports")
    import_size = directory_size("IMPORT")
    iat_size = directory_size("IAT")

    checked_constraints += 1
    if import_count < 10 and import_size > 4096:
        add_risk(
            "PLAUS_LARGE_IMPORT_DIRECTORY_FOR_FEW_IMPORTS", 15,
            "The import directory is large relative to the number of imported functions.",
            {"import_count": import_count, "import_size": import_size},
        )

    expected_iat_upper = 16.0 * max(import_count + 2.0, 1.0)
    checked_constraints += 1
    if iat_size > max(4096.0, expected_iat_upper * 8.0):
        add_risk(
            "PLAUS_IAT_SIZE_DISPROPORTIONATE_TO_IMPORT_COUNT", 15,
            "The IAT size is disproportionate to the imported-function count.",
            {
                "iat_size": iat_size,
                "import_count": import_count,
                "expected_iat_upper": expected_iat_upper,
            },
        )

    checked_constraints += 1
    if import_size >= LARGE_IMPORT_DIRECTORY_THRESHOLD:
        add_risk(
            "PLAUS_VERY_LARGE_IMPORT_DIRECTORY", 15,
            "The import directory is unusually large.",
            {"import_size": import_size},
        )

    checked_constraints += 1
    if iat_size >= LARGE_IAT_DIRECTORY_THRESHOLD:
        add_risk(
            "PLAUS_VERY_LARGE_IAT_DIRECTORY", 15,
            "The IAT directory is unusually large.",
            {"iat_size": iat_size},
        )
    elif iat_size >= MODERATE_IAT_DIRECTORY_THRESHOLD and import_count < 50:
        add_risk(
            "PLAUS_LARGE_IAT_DIRECTORY_FOR_IMPORT_COUNT", 10,
            "The IAT directory is large relative to the imported-function count.",
            {"iat_size": iat_size, "import_count": import_count},
        )

    # -------------------------------------------------------------
    # TLS-directory plausibility
    # -------------------------------------------------------------

    tls_size = directory_size("TLS")
    tls_va = directory_va("TLS")

    checked_constraints += 1
    if 0 < tls_size < MIN_DIRECTORY_SIZE:
        add_hard(
            "PLAUS_IMPLAUSIBLY_SMALL_TLS_DIRECTORY",
            "A present TLS directory is smaller than the minimum plausible structure.",
            {"tls_size": tls_size, "tls_va": tls_va},
        )

    checked_constraints += 1
    if tls_size >= LARGE_TLS_DIRECTORY_THRESHOLD:
        add_risk(
            "PLAUS_LARGE_TLS_DIRECTORY", 15,
            "The TLS directory is unusually large.",
            {"tls_size": tls_size, "tls_va": tls_va},
        )

    # -------------------------------------------------------------
    # Hash sparsity checks tied to exact general counts
    # -------------------------------------------------------------

    import_func_block = x[slice(*SUBRANGES["imports"]["functions_hashed"])]
    export_block = x[slice(*SUBRANGES["exports"]["exports_hashed"])]
    import_nnz = int(np.count_nonzero(np.abs(import_func_block) > PLAUSIBILITY_TOLERANCE))
    export_nnz = int(np.count_nonzero(np.abs(export_block) > PLAUSIBILITY_TOLERANCE))

    checked_constraints += 1
    if import_count > 1000 and import_nnz < 5:
        add_risk(
            "PLAUS_MANY_IMPORTS_SPARSE_HASH_BLOCK", 10,
            "A very large import count is represented by an unusually sparse "
            "function-import hash block.",
            {"import_count": import_count, "import_hash_nnz": import_nnz},
        )

    checked_constraints += 1
    if export_count > 500 and export_nnz < 3:
        add_risk(
            "PLAUS_MANY_EXPORTS_SPARSE_HASH_BLOCK", 10,
            "A very large export count is represented by an unusually sparse "
            "export hash block.",
            {"export_count": export_count, "export_hash_nnz": export_nnz},
        )

    # -------------------------------------------------------------
    # Risk-family aggregation
    # -------------------------------------------------------------

    risk_codes = {item["code"] for item in risk_indicators}
    risk_families = {
        "executable_sections": any(
            code in risk_codes
            for code in {
                "PLAUS_ELEVATED_EXECUTABLE_SECTIONS",
                "PLAUS_MANY_EXECUTABLE_SECTIONS",
            }
        ),
        "writable_sections": any(
            code in risk_codes
            for code in {
                "PLAUS_MANY_WRITABLE_SECTIONS",
                "PLAUS_ALL_OR_MOST_SECTIONS_WRITABLE",
            }
        ),
        "entropy_layout": any(
            code in risk_codes
            for code in {
                "PLAUS_DENSE_SECTION_ENTROPY_HASH_BLOCK",
                "PLAUS_LARGE_SECTION_ENTROPY_HASH_MASS",
            }
        ),
        "directory_size": any(
            code in risk_codes
            for code in {
                "PLAUS_VERY_LARGE_IMPORT_DIRECTORY",
                "PLAUS_VERY_LARGE_IAT_DIRECTORY",
                "PLAUS_LARGE_IAT_DIRECTORY_FOR_IMPORT_COUNT",
                "PLAUS_IAT_SIZE_DISPROPORTIONATE_TO_IMPORT_COUNT",
                "PLAUS_LARGE_IMPORT_DIRECTORY_FOR_FEW_IMPORTS",
                "PLAUS_LARGE_TLS_DIRECTORY",
            }
        ),
        "hash_consistency": any(
            code in risk_codes
            for code in {
                "PLAUS_MANY_IMPORTS_SPARSE_HASH_BLOCK",
                "PLAUS_MANY_EXPORTS_SPARSE_HASH_BLOCK",
            }
        ),
    }

    active_risk_families = [name for name, active in risk_families.items() if active]
    risk_family_count = len(active_risk_families)

    hard_valid = len(hard_violations) == 0

    balanced_valid = (
        hard_valid
        and risk_family_count < PLAUSIBILITY_BALANCED_FAMILY_THRESHOLD
        and risk_score < PLAUSIBILITY_BALANCED_RISK_THRESHOLD
    )

    strict_valid = (
        hard_valid
        and risk_family_count < 2
        and risk_score < PLAUSIBILITY_HIGH_RISK_THRESHOLD
    )

    if not hard_valid:
        status = "plausibility_hard_failure"
    elif risk_score >= PLAUSIBILITY_HIGH_RISK_THRESHOLD or risk_family_count >= 2:
        status = "plausibility_high_risk"
    elif risk_score >= PLAUSIBILITY_REVIEW_THRESHOLD or risk_indicators:
        status = "plausibility_needs_review"
    else:
        status = "plausibility_valid"

    return {
        "constraint": "plausibility",
        "valid": hard_valid,
        "balanced_valid": balanced_valid,
        "strict_valid": strict_valid,
        "status": status,
        "checked_constraints": checked_constraints,
        "risk_score": risk_score,
        "risk_family_count": risk_family_count,
        "active_risk_families": active_risk_families,
        "hard_violation_count": len(hard_violations),
        "risk_indicator_count": len(risk_indicators),
        "advisory_indicator_count": len(advisory_indicators),
        # EMBER v2 has no PE-warning features: kept for v3 report-format parity.
        "active_hard_warning_count": 0,
        "active_high_risk_warning_count": 0,
        "active_packing_sensitive_warning_count": 0,
        "active_hard_warnings": [],
        "active_high_risk_warnings": [],
        "active_packing_sensitive_warnings": [],
        "hard_violations": hard_violations,
        "risk_indicators": risk_indicators,
        "advisory_indicators": advisory_indicators,
    }


# ============================================================
# Rule catalog (AST introspection of the validators above)
# ============================================================

_SECURITY_SKIPPED_SUFFIXES = ("_OUTSIDE_IMAGE", "_EXCEEDS_IMAGE", "_OUTSIDE_VSIZE")


def _extract_rule_codes(
    fn,
    *,
    severity_map: Dict[str, str],
    template_values: Optional[Dict[str, Sequence[str]]] = None,
) -> Dict[str, str]:
    """Extract every literal or templated report code from a validator.

    Supported code expressions: constant strings, f-strings, ``+`` concatenation,
    and placeholders that are a bare template variable (``{directory_name}``)
    or its ``.upper()`` (``{flag_name.upper()}``). The code may be passed either
    as ``code=...`` or as the first positional argument. Anything else fails
    closed instead of silently dropping rules. This is metadata introspection,
    never execution of AST text.
    """
    template_values = template_values or {}
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))

    def render(node, bindings):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            return "".join(render(part, bindings) for part in node.values)
        if isinstance(node, ast.FormattedValue):
            return render(node.value, bindings)
        if isinstance(node, ast.Name) and node.id in bindings:
            return bindings[node.id]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "upper"
            and not node.args
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in bindings
        ):
            return bindings[node.func.value.id].upper()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return render(node.left, bindings) + render(node.right, bindings)
        raise ValueError(f"Unsupported rule code AST: {ast.dump(node)}")

    catalog: Dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in severity_map:
            continue

        code_node = next((k.value for k in node.keywords if k.arg == "code"), None)
        if code_node is None and node.args:
            code_node = node.args[0]
        if code_node is None:
            raise ValueError(f"Missing rule code at line {node.lineno}")

        used = {
            n.id
            for n in ast.walk(code_node)
            if isinstance(n, ast.Name) and n.id in template_values
        }
        if len(used) > 1:
            raise ValueError(f"Multiple template variables in one code: {sorted(used)}")

        if used:
            variable = next(iter(used))
            bindings_list = [{variable: str(v)} for v in template_values[variable]]
        else:
            bindings_list = [{}]

        for bindings in bindings_list:
            code = render(code_node, bindings)
            if bindings.get("directory_name") == "SECURITY" and code.endswith(
                _SECURITY_SKIPPED_SUFFIXES
            ):
                continue  # SECURITY is a file-offset directory; rule never fires.
            severity = severity_map[node.func.id]
            if code in catalog and catalog[code] != severity:
                raise ValueError(f"Inconsistent severities for {code}")
            catalog[code] = severity
    return catalog


def _rule_catalog() -> List[Dict[str, str]]:
    """Full inventory of BOTH v2 manual validators, without heuristic truncation."""
    plaus = _extract_rule_codes(
        validate_plausibility_constraints,
        severity_map={
            "add_hard": "hard",
            "add_risk": "risk",
            "add_advisory": "advisory",
        },
    )
    relational = _extract_rule_codes(
        validate_relational_constraints,
        severity_map={"add_hard": "hard", "add_warning": "advisory"},
        template_values={
            "directory_name": tuple(DIR_ORDER),
            "flag_name": tuple(flag for flag, _ in GENERAL_FLAG_DIRECTORY_PAIRS),
        },
    )
    collisions = set(plaus) & set(relational)
    if collisions:
        raise RuntimeError(f"Overlapping manual validator codes: {sorted(collisions)}")
    return [
        {
            "code": code,
            "severity": severity,
            "original_family": family,
            "evaluator": evaluator,
        }
        for family, evaluator, records in (
            ("relational", EVALUATOR_RELATIONAL, relational),
            ("plausibility", EVALUATOR_PLAUSIBILITY, plaus),
        )
        for code, severity in sorted(records.items())
    ]


# ============================================================
# Predicate evaluation
# ============================================================

def evaluate_registered_predicates(vector: np.ndarray, specs, *, warnings_file=None):
    """Evaluate both exact manual validators once and dispatch by registered code.

    ``warnings_file`` is accepted only for call-signature parity with the v3
    module; EMBER v2 has no PE-warning features, so it is ignored.

    The relational validator can emit multiple violations with the same code
    (e.g. a subcount check for several different features). All are preserved.
    """
    del warnings_file
    from constraint_mining.schema import ConstraintSpec

    rel_report = validate_relational_constraints(vector)
    plaus_report = validate_plausibility_constraints(vector)

    active: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def gather(evaluator, report, field, severity):
        for item in report[field]:
            key = (evaluator, item["code"])
            record = active.setdefault(
                key, {"triggered": True, "severity": severity, "details": []}
            )
            record["details"].append(item)

    gather(EVALUATOR_RELATIONAL, rel_report, "hard_violations", "hard")
    gather(EVALUATOR_RELATIONAL, rel_report, "warnings", "advisory")
    gather(EVALUATOR_PLAUSIBILITY, plaus_report, "hard_violations", "hard")
    gather(EVALUATOR_PLAUSIBILITY, plaus_report, "risk_indicators", "risk")
    gather(EVALUATOR_PLAUSIBILITY, plaus_report, "advisory_indicators", "advisory")

    allowed = {EVALUATOR_RELATIONAL, EVALUATOR_PLAUSIBILITY}
    registered = set()
    results = {}
    for spec in specs:
        if not isinstance(spec, ConstraintSpec) or spec.predicate is None:
            raise TypeError("Expected ConstraintSpec with PredicateSpec")
        evaluator, code = spec.predicate.evaluator, spec.predicate.rule_code
        if evaluator not in allowed:
            raise ValueError(f"Unregistered evaluator {evaluator}")
        key = (evaluator, code)
        if key in registered:
            raise ValueError(f"Duplicate registered predicate {key}")
        registered.add(key)
        results[code] = active.get(
            key,
            {
                "triggered": False,
                "severity": spec.provenance["severity"],
                "details": [],
            },
        )
    missing = set(active) - registered
    if missing:
        raise RuntimeError(f"Unregistered triggered rules: {sorted(missing)}")
    return {
        "rules": results,
        "summary": {"relational": rel_report, "plausibility": plaus_report},
    }


# ============================================================
# Catalog generation
# ============================================================

def run(
    *,
    config: str,
    manifest: str | None = None,
    output_dir: str,
    warnings_file: str | None = None,
):
    """Save one schema-v2 catalog for *all* expert-defined EMBER v2 PE checks."""
    del manifest  # Explicit domain knowledge, not dataset mining.
    del warnings_file  # No PE-warning features in EMBER v2; kept for CLI parity.
    from constraint_mining.schema import (
        ConstraintCatalog,
        ConstraintSpec,
        PredicateSpec,
        Applicability,
        Tolerance,
        make_constraint_id,
    )
    from constraint_mining.constraints.type_constraints import load_feature_names

    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    dimension = int(cfg["dimension"])
    if dimension != DIM:
        raise ValueError(f"Manual PE plausibility (v2) expects {DIM} EMBER v2 features")
    names = load_feature_names(cfg.get("feature_names"), dimension)
    names_payload = json.dumps(names, ensure_ascii=False, separators=(",", ":"))
    schema_id = "ordered_names_sha256:" + hashlib.sha256(
        names_payload.encode("utf-8")
    ).hexdigest()

    rules = _rule_catalog()
    if not rules:
        raise RuntimeError("No manual PE rules found")

    specs = []
    for item in rules:
        code, severity, family, evaluator = (
            item["code"],
            item["severity"],
            item["original_family"],
            item["evaluator"],
        )
        specs.append(
            ConstraintSpec(
                id=make_constraint_id(
                    "plausibility",
                    {"registered_evaluator": evaluator, "rule_code": code},
                ),
                category="plausibility",
                method="expert_defined",
                predicate=PredicateSpec(evaluator=evaluator, rule_code=code),
                applicability=Applicability(requires_original=False),
                tolerance=Tolerance(
                    absolute=(
                        RELATIONAL_TOLERANCE
                        if family == "relational"
                        else PLAUSIBILITY_TOLERANCE
                    ),
                    relative=0,
                ),
                enforcement="provisional",
                evidence={"validation_status": "not_validated_in_this_stage"},
                provenance={
                    "rule_code": code,
                    "original_family": family,
                    "severity": severity,
                    "source": "manual_pe_validator",
                    "ember_version": 2,
                    "evaluation_policy": "registered_python_evaluator",
                },
            )
        )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    catalog = ConstraintCatalog(
        feature_dimension=dimension,
        feature_schema_id=schema_id,
        constraints=specs,
        feature_names=tuple(names),
        representation="raw",
        metadata={
            "stage": "plausibility",
            "method": "expert_defined",
            "ember_version": 2,
            "contains_original_families": ["relational", "plausibility"],
            "manual_relational_count": sum(r["original_family"] == "relational" for r in rules),
            "manual_plausibility_count": sum(r["original_family"] == "plausibility" for r in rules),
            "note": (
                "Registered exact Python predicates; not differentiable "
                "TabularBench ASTs. All provisional."
            ),
        },
    )
    target = output / "plausibility_constraints.json"
    catalog.save(target)
    loaded = ConstraintCatalog.load(target)
    if [r.id for r in loaded.constraints] != [r.id for r in specs]:
        raise RuntimeError("Combined manual plausibility round-trip mismatch")
    return specs


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--out", required=True)
    parser.add_argument("--warnings-file")  # accepted for parity; unused in v2
    args = parser.parse_args()
    specs = run(
        config=args.config,
        manifest=args.manifest,
        output_dir=args.out,
        warnings_file=args.warnings_file,
    )
    from collections import Counter

    count = Counter(s.provenance["original_family"] for s in specs)
    print(
        json.dumps(
            {
                "constraints": len(specs),
                "by_original_family": dict(count),
                "catalog": str(Path(args.out) / "plausibility_constraints.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()