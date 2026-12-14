"""Expert-defined PE plausibility checks for EMBER-2024 v3.

The original predicates are preserved from the supplied manual validator.
The output catalog describes Python-evaluable rules, not TabularBench AST rules.
"""
from __future__ import annotations
import ast
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from ember_features.v3_constants import *

WARNINGS_FILE = Path("assets/pefile_warnings.txt")
EXPECTED_WARNING_COUNT = 87

HARD_NONFUNCTIONAL_WARNING_PATTERNS = {
    "Invalid relocation information. Can't read...",
    "Invalid TLS information. Can't read...",
}

HIGH_RISK_NONFUNCTIONAL_WARNING_PATTERNS = {
    "Error parsing the import directory at RVA...",
    "Invalid relocation information. VirtualAddress outside...",
    "Invalid resources directory. Can't read...",
}

PACKING_SENSITIVE_WARNING_PATTERNS = {
    "Suspicious flags set for section...",
    "Error parsing the resources directory. The directory contains...",
    "Damaged Import Table information...",
    "Error parsing the import table. Invalid data at RVA...",
    "Too many errors parsing the import directory...",
    "Corrupt header...",
    "SizeOfHeaders is smaller than AddressOfEntryPoint...",
    "AddressOfEntryPoint lies outside the sections' boundaries...",
    "Error parsing the import directory. Invalid Import data at RVA...",
    "...PointerToRawData points beyond the end of the file.",
    "...SizeOfRawData is larger than file.",
    "Invalid VS_VERSION_INFO block...",
    "Imported symbols contain entries typical of packed executables...",
}

HIGH_RISK_WARNING_SCORE = 20
PACKING_SENSITIVE_WARNING_SCORE = 0
    
    
TYPE_TOLERANCE = 1e-6
RANGE_TOLERANCE = 1e-6
MONOTONICITY_TOLERANCE = 1e-6
CHANGE_TOLERANCE = 1e-6
PLAUSIBILITY_TOLERANCE = 1e-6
RELATIONAL_TOLERANCE = 1e-3
HISTOGRAM_SUM_TOLERANCE = 1e-2

MIN_DIRECTORY_SIZE = 8

WARNING_HARD_THRESHOLD = 3.0
WARNING_RISK_THRESHOLD = 2.0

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

ENTROPY_THRESHOLD = 7.0
MIN_DIRECTORY_SIZE = 8.0

PLAUSIBILITY_REVIEW_THRESHOLD = 20
PLAUSIBILITY_HIGH_RISK_THRESHOLD = 35

RELATIONAL_BALANCED_WARNING_THRESHOLD = 2
PLAUSIBILITY_BALANCED_RISK_THRESHOLD = 50
PLAUSIBILITY_BALANCED_FAMILY_THRESHOLD = 3

SECTION_ENTROPY_HASHED_RANGE = slice(881, 931)




def load_warning_feature_map(
    warnings_file: Path,
    pefilewarnings_start: int,
) -> Dict[str, int]:
    """
    Map canonical PEFile warning patterns to global EMBER feature indices.

    The line order in ``warnings_file`` must match the extractor's
    PEFormatWarnings ordering.
    """
    if not warnings_file.exists():
        raise FileNotFoundError(
            f"PE warning file not found: {warnings_file}"
        )

    warning_to_feature_index: Dict[str, int] = {}

    with warnings_file.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for local_index, line in enumerate(handle):
            warning_pattern = line.strip()

            if not warning_pattern:
                continue

            if warning_pattern in warning_to_feature_index:
                raise ValueError(
                    f"Duplicate warning pattern: {warning_pattern!r}"
                )

            warning_to_feature_index[warning_pattern] = (
                pefilewarnings_start + local_index
            )

    if len(warning_to_feature_index) != EXPECTED_WARNING_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_WARNING_COUNT} warning patterns, "
            f"got {len(warning_to_feature_index)} from "
            f"{warnings_file}."
        )

    return warning_to_feature_index


def resolve_warning_feature_group(
    warning_patterns: set[str],
    warning_feature_map: Dict[str, int],
    group_name: str,
) -> Dict[str, int]:
    """
    Resolve a warning-pattern set to global feature indices and fail
    loudly if the warning file does not contain an expected pattern.
    """
    missing = warning_patterns - set(warning_feature_map)

    if missing:
        raise KeyError(
            f"{group_name}: warning patterns absent from "
            f"{WARNINGS_FILE}: {sorted(missing)}"
        )

    return {
        warning: warning_feature_map[warning]
        for warning in sorted(warning_patterns)
    }


WARNING_FEATURE_MAP = {}
HARD_NONFUNCTIONAL_WARNINGS = {}
HIGH_RISK_NONFUNCTIONAL_WARNINGS = {}
PACKING_SENSITIVE_WARNINGS = {}


def _initialize_warning_mappings(source):
    global WARNINGS_FILE, WARNING_FEATURE_MAP
    global HARD_NONFUNCTIONAL_WARNINGS, HIGH_RISK_NONFUNCTIONAL_WARNINGS, PACKING_SENSITIVE_WARNINGS
    WARNINGS_FILE = Path(source)
    WARNING_FEATURE_MAP = load_warning_feature_map(WARNINGS_FILE, int(IDX["pewarnings_start"]))
    HARD_NONFUNCTIONAL_WARNINGS = resolve_warning_feature_group(HARD_NONFUNCTIONAL_WARNING_PATTERNS, WARNING_FEATURE_MAP, "hard_nonfunctional")
    HIGH_RISK_NONFUNCTIONAL_WARNINGS = resolve_warning_feature_group(HIGH_RISK_NONFUNCTIONAL_WARNING_PATTERNS, WARNING_FEATURE_MAP, "high_risk_nonfunctional")
    PACKING_SENSITIVE_WARNINGS = resolve_warning_feature_group(PACKING_SENSITIVE_WARNING_PATTERNS, WARNING_FEATURE_MAP, "packing_sensitive")


def validate_plausibility_constraints(
    vector: np.ndarray,
) -> Dict[str, Any]:
    """
    Evaluate static PE plausibility indicators from an EMBER v3 vector.

    These checks identify unusual or suspicious feature combinations.
    They are separate from formal type, range, mutability,
    monotonicity, and relational constraints.

    Parameters
    ----------
    vector:
        Raw EMBER v3 feature vector with shape (2568,).

    Returns
    -------
    dict
        Plausibility status, risk score, hard failures, and
        diagnostic risk indicators.
    """
    if not WARNING_FEATURE_MAP:
        _initialize_warning_mappings(WARNINGS_FILE)
    x = np.asarray(
        vector,
        dtype=np.float64,
    ).reshape(-1)

    if x.shape != (2568,):
        raise ValueError(
            f"Expected vector shape (2568,), got {x.shape}."
        )

    hard_violations: List[Dict[str, Any]] = []
    risk_indicators: List[Dict[str, Any]] = []
    advisory_indicators: List[Dict[str, Any]] = []
    risk_score = 0
    checked_constraints = 0

    def feature(name: str) -> float:
        return float(x[IDX[name]])

    def directory_size(name: str) -> float:
        size_index, _ = DIR[name]
        return float(x[size_index])

    def directory_va(name: str) -> float:
        _, va_index = DIR[name]
        return float(x[va_index])

    def add_hard(
        code: str,
        message: str,
        values: Optional[Dict[str, float]] = None,
    ) -> None:
        hard_violations.append(
            {
                "code": code,
                "message": message,
                "values": values or {},
            }
        )

    def add_risk(
        code: str,
        score: int,
        message: str,
        values: Optional[Dict[str, float]] = None,
    ) -> None:
        nonlocal risk_score

        risk_score += score

        risk_indicators.append(
            {
                "code": code,
                "score": score,
                "message": message,
                "values": values or {},
            }
        )

    def add_advisory(
        code: str,
        message: str,
        values: Optional[Dict[str, Any]] = None,
    ) -> None:
        advisory_indicators.append(
            {
                "code": code,
                "message": message,
                "values": values or {},
            }
        )

    def get_active_warning_features(
        warning_mapping: Dict[str, int],
    ) -> List[Dict[str, Any]]:
        active: List[Dict[str, Any]] = []

        for warning_pattern, feature_index in warning_mapping.items():
            value = float(x[feature_index])

            if value >= 0.5:
                active.append(
                    {
                        "warning": warning_pattern,
                        "feature_index": int(feature_index),
                        "feature_value": value,
                    }
                )

        return active

    # -------------------------------------------------------------
    # PE-warning plausibility
    # -------------------------------------------------------------

    warning_count = feature("pewarnings_count")
    warning_start = IDX["pewarnings_start"]

    warning_indicators = x[
        warning_start:warning_start + 87
    ]

    active_warning_count = float(
        np.sum(warning_indicators > 0.5)
    )

    checked_constraints += 1

    if (
        warning_count < 0
        or warning_count > 87
        or not np.isclose(
            warning_count,
            np.round(warning_count),
            atol=1e-3,
            rtol=0.0,
        )
    ):
        add_risk(
            code="PLAUS_WARNING_COUNT_NOT_PLAUSIBLE",
            score=15,
            message=(
                "PE warning count is outside its expected "
                "integer range."
            ),
            values={
                "warning_count": warning_count,
            },
        )

    checked_constraints += 1

    if abs(
        warning_count - active_warning_count
    ) > 1.5:
        add_risk(
            code="PLAUS_WARNING_COUNT_BLOCK_MISMATCH",
            score=15,
            message=(
                "PE warning count does not match the "
                "number of active warning indicators."
            ),
            values={
                "warning_count": warning_count,
                "active_warning_count": active_warning_count,
            },
        )

    checked_constraints += 1

    if warning_count >= WARNING_HARD_THRESHOLD:
        add_risk(
            code="PLAUS_MANY_PE_WARNINGS",
            score=10,
            message="The vector contains many PE warnings.",
            values={
                "warning_count": warning_count,
            },
        )
    elif warning_count >= WARNING_RISK_THRESHOLD:
        add_risk(
            code="PLAUS_MULTIPLE_PE_WARNINGS",
            score=5,
            message=(
                "The vector contains multiple PE warnings."
            ),
            values={
                "warning_count": warning_count,
            },
        )

    active_hard_warnings = get_active_warning_features(
        HARD_NONFUNCTIONAL_WARNINGS
    )
    active_high_risk_warnings = get_active_warning_features(
        HIGH_RISK_NONFUNCTIONAL_WARNINGS
    )
    active_packing_sensitive_warnings = get_active_warning_features(
        PACKING_SENSITIVE_WARNINGS
    )

    checked_constraints += 1

    if active_hard_warnings:
        add_hard(
            code="PLAUS_EMPIRICAL_FATAL_PE_WARNING",
            message=(
                "The vector contains PEFile warnings observed in "
                "sandbox-nonfunctional samples but absent from the "
                "evaluated functional unpacked and packed sets."
            ),
            values={
                "active_warning_count": len(active_hard_warnings),
                "active_warnings": active_hard_warnings,
            },
        )

    checked_constraints += 1

    if active_high_risk_warnings:
        add_risk(
            code="PLAUS_HIGH_RISK_PE_WARNING",
            score=HIGH_RISK_WARNING_SCORE,
            message=(
                "The vector contains PEFile warnings strongly "
                "enriched in sandbox-nonfunctional samples."
            ),
            values={
                "active_warning_count": len(
                    active_high_risk_warnings
                ),
                "active_warnings": active_high_risk_warnings,
            },
        )

    checked_constraints += 1

    if active_packing_sensitive_warnings:
        add_advisory(
            code="PLAUS_PACKING_SENSITIVE_PE_WARNING",
            message=(
                "The vector contains PEFile warnings also observed "
                "in functional packed executables. These warnings "
                "are recorded diagnostically and do not invalidate "
                "the vector by themselves."
            ),
            values={
                "active_warning_count": len(
                    active_packing_sensitive_warnings
                ),
                "active_warnings": (
                    active_packing_sensitive_warnings
                ),
                "risk_score_contribution": (
                    PACKING_SENSITIVE_WARNING_SCORE
                ),
            },
        )

    # -------------------------------------------------------------
    # Section-layout plausibility
    # -------------------------------------------------------------

    section_count = feature("section_n_sections")
    header_section_count = feature(
        "header_number_of_sections"
    )
    executable_sections = feature("section_n_rx")
    writable_sections = feature("section_n_w")

    minimum_entropy = feature(
        "section_min_entropy"
    )
    maximum_entropy = feature(
        "section_max_entropy"
    )

    checked_constraints += 1

    if section_count > MANY_SECTIONS_THRESHOLD:
        add_risk(
            code="PLAUS_MANY_SECTIONS",
            score=15,
            message=(
                "The executable contains an unusually "
                "large number of sections."
            ),
            values={
                "section_count": section_count,
            },
        )

    checked_constraints += 1

    if (
        executable_sections
        >= MANY_EXECUTABLE_SECTIONS_THRESHOLD
    ):
        add_risk(
            code="PLAUS_MANY_EXECUTABLE_SECTIONS",
            score=20,
            message=(
                "The executable contains many executable "
                "sections."
            ),
            values={
                "executable_sections": executable_sections,
            },
        )

    elif (
        executable_sections
        >= ELEVATED_EXECUTABLE_SECTIONS_THRESHOLD
    ):
        add_risk(
            code="PLAUS_ELEVATED_EXECUTABLE_SECTIONS",
            score=10,
            message=(
                "The executable contains an elevated "
                "number of executable sections."
            ),
            values={
                "executable_sections": executable_sections,
            },
        )

    checked_constraints += 1

    if (
        writable_sections
        >= MANY_WRITABLE_SECTIONS_THRESHOLD
    ):
        add_risk(
            code="PLAUS_MANY_WRITABLE_SECTIONS",
            score=10,
            message=(
                "The executable contains many writable "
                "sections."
            ),
            values={
                "writable_sections": writable_sections,
            },
        )

    checked_constraints += 1

    if (
        section_count >= 5
        and writable_sections
        >= section_count - PLAUSIBILITY_TOLERANCE
    ):
        add_risk(
            code="PLAUS_ALL_OR_MOST_SECTIONS_WRITABLE",
            score=10,
            message=(
                "All or nearly all sections are writable."
            ),
            values={
                "writable_sections": writable_sections,
                "section_count": section_count,
            },
        )

    checked_constraints += 1

    if not np.isclose(
        section_count,
        header_section_count,
        atol=1e-3,
        rtol=0.0,
    ):
        add_hard(
            code="PLAUS_SECTION_HEADER_COUNT_DISAGREEMENT",
            message=(
                "The section-summary count disagrees "
                "with the COFF-header section count."
            ),
            values={
                "section_count": section_count,
                "header_section_count": header_section_count,
            },
        )

    checked_constraints += 1

    if (
        executable_sections
        >= ELEVATED_EXECUTABLE_SECTIONS_THRESHOLD
        and warning_count >= WARNING_RISK_THRESHOLD
    ):
        add_risk(
            code=(
                "PLAUS_EXECUTABLE_SECTION_WARNING_"
                "COMBINATION"
            ),
            score=10,
            message=(
                "Multiple executable sections combined with PE "
                "warnings increase plausibility risk, but this "
                "pattern can also occur in packed executables."
            ),
            values={
                "executable_sections": executable_sections,
                "warning_count": warning_count,
            },
        )

    checked_constraints += 1

    if (
        executable_sections
        >= ELEVATED_EXECUTABLE_SECTIONS_THRESHOLD
        and section_count
        >= COMPLEX_SECTION_COUNT_THRESHOLD
        and maximum_entropy >= ENTROPY_THRESHOLD
    ):
        add_risk(
            code="PLAUS_COMPLEX_HIGH_ENTROPY_LAYOUT",
            score=20,
            message=(
                "The vector represents a complex section "
                "layout with high entropy."
            ),
            values={
                "executable_sections": executable_sections,
                "section_count": section_count,
                "maximum_entropy": maximum_entropy,
            },
        )

    checked_constraints += 1

    if (
        maximum_entropy >= ENTROPY_THRESHOLD
        and minimum_entropy <= 1e-3
        and section_count >= 8
    ):
        add_risk(
            code="PLAUS_WIDE_SECTION_ENTROPY_SPREAD",
            score=10,
            message=(
                "The executable has a wide section-entropy "
                "spread and many sections."
            ),
            values={
                "minimum_entropy": minimum_entropy,
                "maximum_entropy": maximum_entropy,
                "section_count": section_count,
            },
        )

    # -------------------------------------------------------------
    # Section hashed-feature plausibility
    # -------------------------------------------------------------

    section_entropy_block = np.asarray(
        x[SECTION_ENTROPY_HASHED_RANGE],
        dtype=np.float64,
    )

    section_entropy_nnz = float(
        np.sum(
            np.abs(section_entropy_block)
            > PLAUSIBILITY_TOLERANCE
        )
    )

    section_entropy_l1 = float(
        np.sum(np.abs(section_entropy_block))
    )

    checked_constraints += 1

    if (
        section_entropy_nnz
        >= SECTION_ENTROPY_HASHED_NNZ_THRESHOLD
        and executable_sections >= 3
    ):
        add_hard(
            code="PLAUS_DENSE_SECTION_ENTROPY_HASH_BLOCK",
            message=(
                "The section-entropy hash block is dense "
                "and accompanied by several executable "
                "sections."
            ),
            values={
                "section_entropy_nnz": section_entropy_nnz,
                "executable_sections": executable_sections,
            },
        )

    checked_constraints += 1

    if (
        section_entropy_l1
        >= SECTION_ENTROPY_HASHED_L1_THRESHOLD
        and executable_sections >= 3
    ):
        add_risk(
            code="PLAUS_LARGE_SECTION_ENTROPY_HASH_MASS",
            score=10,
            message=(
                "The section-entropy hashed block has "
                "unusually large total magnitude."
            ),
            values={
                "section_entropy_l1": section_entropy_l1,
                "executable_sections": executable_sections,
            },
        )

    # -------------------------------------------------------------
    # Import and IAT plausibility
    # -------------------------------------------------------------

    number_of_imports = feature(
        "imports_num_imports"
    )

    number_of_libraries = feature(
        "imports_num_libs"
    )

    import_size = directory_size("IMPORT")
    iat_size = directory_size("IAT")

    checked_constraints += 1

    if (
        number_of_imports < 10
        and import_size > 4096
    ):
        add_risk(
            code=(
                "PLAUS_LARGE_IMPORT_DIRECTORY_FOR_"
                "FEW_IMPORTS"
            ),
            score=15,
            message=(
                "The import directory is large relative "
                "to the number of imported functions."
            ),
            values={
                "number_of_imports": number_of_imports,
                "import_size": import_size,
            },
        )

    expected_iat_upper = (
        16.0
        * max(
            number_of_imports
            + number_of_libraries
            + 2.0,
            1.0,
        )
    )

    checked_constraints += 1

    if iat_size > max(
        4096.0,
        expected_iat_upper * 8.0,
    ):
        add_risk(
            code=(
                "PLAUS_IAT_SIZE_DISPROPORTIONATE_"
                "TO_IMPORT_COUNT"
            ),
            score=15,
            message=(
                "The IAT size is disproportionate to "
                "the reported import count."
            ),
            values={
                "iat_size": iat_size,
                "number_of_imports": number_of_imports,
                "number_of_libraries": number_of_libraries,
                "expected_iat_upper": expected_iat_upper,
            },
        )

    checked_constraints += 1

    if (
        import_size
        >= LARGE_IMPORT_DIRECTORY_THRESHOLD
        and warning_count >= 2
    ):
        add_hard(
            code=(
                "PLAUS_LARGE_IMPORT_DIRECTORY_WITH_"
                "WARNINGS"
            ),
            message=(
                "A very large import directory combined "
                "with PE warnings is implausible."
            ),
            values={
                "import_size": import_size,
                "warning_count": warning_count,
            },
        )

    elif (
        import_size
        >= LARGE_IMPORT_DIRECTORY_THRESHOLD
    ):
        add_risk(
            code="PLAUS_VERY_LARGE_IMPORT_DIRECTORY",
            score=15,
            message=(
                "The import directory is unusually large."
            ),
            values={
                "import_size": import_size,
            },
        )

    checked_constraints += 1

    if iat_size >= LARGE_IAT_DIRECTORY_THRESHOLD:
        add_risk(
            code="PLAUS_VERY_LARGE_IAT_DIRECTORY",
            score=15,
            message="The IAT directory is unusually large.",
            values={
                "iat_size": iat_size,
            },
        )

    elif (
        iat_size >= MODERATE_IAT_DIRECTORY_THRESHOLD
        and number_of_imports < 50
    ):
        add_risk(
            code=(
                "PLAUS_LARGE_IAT_DIRECTORY_FOR_"
                "IMPORT_COUNT"
            ),
            score=10,
            message=(
                "The IAT directory is large relative "
                "to the reported import count."
            ),
            values={
                "iat_size": iat_size,
                "number_of_imports": number_of_imports,
            },
        )

    # -------------------------------------------------------------
    # TLS-directory plausibility
    # -------------------------------------------------------------

    tls_size = directory_size("TLS")
    tls_va = directory_va("TLS")

    checked_constraints += 1

    if (
        0 < tls_size < MIN_DIRECTORY_SIZE
    ):
        add_hard(
            code="PLAUS_IMPLAUSIBLY_SMALL_TLS_DIRECTORY",
            message=(
                "A present TLS directory is smaller "
                "than the minimum plausible structure."
            ),
            values={
                "tls_size": tls_size,
                "tls_va": tls_va,
            },
        )

    checked_constraints += 1

    if tls_size >= LARGE_TLS_DIRECTORY_THRESHOLD:
        add_hard(
            code="PLAUS_LARGE_TLS_DIRECTORY",
            message=(
                "The TLS directory is unusually large."
            ),
            values={
                "tls_size": tls_size,
                "tls_va": tls_va,
            },
        )

    # -------------------------------------------------------------
    # Header/data-size plausibility
    # -------------------------------------------------------------

    initialized_data_size = feature(
        "header_sizeof_initialized_data"
    )

    checked_constraints += 1

    if (
        initialized_data_size
        <= TINY_INITIALIZED_DATA_THRESHOLD
        and section_count >= 8
    ):
        add_risk(
            code=(
                "PLAUS_TINY_INITIALIZED_DATA_WITH_"
                "MANY_SECTIONS"
            ),
            score=10,
            message=(
                "The executable has very little initialized "
                "data despite a complex section layout."
            ),
            values={
                "initialized_data_size": (
                    initialized_data_size
                ),
                "section_count": section_count,
            },
        )

    # -------------------------------------------------------------
    # Risk-family aggregation
    # -------------------------------------------------------------

    risk_codes = {
        item["code"]
        for item in risk_indicators
    }

    risk_families = {
        "warnings": any(
            code in risk_codes
            for code in {
                "PLAUS_MULTIPLE_PE_WARNINGS",
                "PLAUS_MANY_PE_WARNINGS",
                "PLAUS_WARNING_COUNT_BLOCK_MISMATCH",
                "PLAUS_WARNING_COUNT_NOT_PLAUSIBLE",
                "PLAUS_HIGH_RISK_PE_WARNING",
            }
        ),
        "executable_sections": any(
            code in risk_codes
            for code in {
                "PLAUS_ELEVATED_EXECUTABLE_SECTIONS",
                "PLAUS_MANY_EXECUTABLE_SECTIONS",
                "PLAUS_EXECUTABLE_SECTION_WARNING_COMBINATION",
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
                "PLAUS_COMPLEX_HIGH_ENTROPY_LAYOUT",
                "PLAUS_WIDE_SECTION_ENTROPY_SPREAD",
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
            }
        ),
        "header_size": any(
            code in risk_codes
            for code in {
                "PLAUS_TINY_INITIALIZED_DATA_WITH_MANY_SECTIONS",
            }
        ),
    }

    active_risk_families = [
        name
        for name, active in risk_families.items()
        if active
    ]

    risk_family_count = len(
        active_risk_families
    )

    hard_valid = (
        len(hard_violations) == 0
    )

    balanced_valid = (
        hard_valid
        and risk_family_count < PLAUSIBILITY_BALANCED_FAMILY_THRESHOLD
        and risk_score < PLAUSIBILITY_BALANCED_RISK_THRESHOLD
    )

    strict_valid = (
        hard_valid
        and risk_family_count < 2
        and risk_score
        < PLAUSIBILITY_HIGH_RISK_THRESHOLD
    )

    if not hard_valid:
        status = "plausibility_hard_failure"

    elif (
        risk_score
        >= PLAUSIBILITY_HIGH_RISK_THRESHOLD
        or risk_family_count >= 2
    ):
        status = "plausibility_high_risk"

    elif (
        risk_score
        >= PLAUSIBILITY_REVIEW_THRESHOLD
        or risk_indicators
    ):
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
        "hard_violation_count": len(
            hard_violations
        ),
        "risk_indicator_count": len(
            risk_indicators
        ),
        "advisory_indicator_count": len(
            advisory_indicators
        ),
        "active_hard_warning_count": len(
            active_hard_warnings
        ),
        "active_high_risk_warning_count": len(
            active_high_risk_warnings
        ),
        "active_packing_sensitive_warning_count": len(
            active_packing_sensitive_warnings
        ),
        "active_hard_warnings": active_hard_warnings,
        "active_high_risk_warnings": active_high_risk_warnings,
        "active_packing_sensitive_warnings": (
            active_packing_sensitive_warnings
        ),
        "hard_violations": hard_violations,
        "risk_indicators": risk_indicators,
        "advisory_indicators": advisory_indicators,
    }


# ---------------------------------------------------------------------------
# Expert-defined structural relationships from the original PE validator.
# These are deliberately categorized as plausibility (not automatically mined
# relational rules), while preserving original_family in provenance.
# ---------------------------------------------------------------------------

def get_first_index_from_subrange(name: str, field: str) -> Optional[int]:
    """
    Safely get SUBRANGES[name][field][0] if it exists.
    This keeps the validator robust if a key is missing.
    """
    try:
        return int(SUBRANGES[name][field][0])
    except Exception:
        return None

def validate_relational_constraints(
    vector: np.ndarray,
    tolerance: float = RELATIONAL_TOLERANCE,
) -> Dict[str, Any]:
    """
    Validate deterministic relationships between EMBER v3 features.

    This method checks cross-feature consistency only. It intentionally
    excludes:

      - feature type constraints;
      - individual minimum/maximum constraints;
      - mutability constraints;
      - monotonicity constraints;
      - dataset-derived plausibility heuristics.

    Parameters
    ----------
    vector:
        One raw EMBER v3 feature vector with shape (2568,).

    tolerance:
        Numerical tolerance used when comparing related values.

    Returns
    -------
    dict
        Overall validity, hard violations, warnings, and checked
        relational constraints.
    """
    #print("Relational constraints")

    x = np.asarray(
        vector,
        dtype=np.float64,
    ).reshape(-1)

    if x.shape != (2568,):
        raise ValueError(
            f"Expected vector shape (2568,), got {x.shape}."
        )

    hard_violations: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    checked_constraints = 0

    def add_hard(
        code: str,
        message: str,
        features: List[str],
        values: Optional[Dict[str, float]] = None,
    ) -> None:
        hard_violations.append(
            {
                "code": code,
                "message": message,
                "features": features,
                "values": values or {},
            }
        )

    def add_warning(
        code: str,
        message: str,
        features: List[str],
        values: Optional[Dict[str, float]] = None,
    ) -> None:
        warnings.append(
            {
                "code": code,
                "message": message,
                "features": features,
                "values": values or {},
            }
        )

    def feature(name: str) -> float:
        return float(x[IDX[name]])

    def directory_values(
        directory_name: str,
    ) -> Tuple[float, float]:
        size_index, va_index = DIR[directory_name]

        return (
            float(x[size_index]),
            float(x[va_index]),
        )

    def directory_present(
        directory_name: str,
    ) -> bool:
        size, virtual_address = directory_values(
            directory_name
        )

        return (
            size > tolerance
            or virtual_address > tolerance
        )

    # -------------------------------------------------------------
    # 1. Normalized histogram relationships
    # -------------------------------------------------------------

    checked_constraints += 1

    histogram_sum = float(
        np.sum(x[HIST_RANGE])
    )

    if not np.isclose(
        histogram_sum,
        1.0,
        atol=HISTOGRAM_SUM_TOLERANCE,
        rtol=0.0,
    ):
        add_hard(
            code="REL_BYTE_HISTOGRAM_SUM",
            message=(
                "Normalized byte-histogram bins must sum "
                "approximately to one."
            ),
            features=["histogram"],
            values={
                "observed_sum": histogram_sum,
                "expected_sum": 1.0,
            },
        )

    checked_constraints += 1

    byteentropy_sum = float(
        np.sum(x[BYTEENTROPY_RANGE])
    )

    if not np.isclose(
        byteentropy_sum,
        1.0,
        atol=HISTOGRAM_SUM_TOLERANCE,
        rtol=0.0,
    ):
        add_hard(
            code="REL_BYTEENTROPY_HISTOGRAM_SUM",
            message=(
                "Normalized byte-entropy histogram bins "
                "must sum approximately to one."
            ),
            features=["byteentropy"],
            values={
                "observed_sum": byteentropy_sum,
                "expected_sum": 1.0,
            },
        )

    # -------------------------------------------------------------
    # 2. PE identity agreement
    # -------------------------------------------------------------

    is_pe = feature("general_is_pe")
    start_byte_0 = feature(
        "general_start_byte_0"
    )
    start_byte_1 = feature(
        "general_start_byte_1"
    )
    dos_magic = feature(
        "header_dos_e_magic"
    )

    has_mz_start = (
        round(start_byte_0) == 0x4D
        and round(start_byte_1) == 0x5A
    )

    has_mz_magic = (
        abs(dos_magic - 0x5A4D)
        <= tolerance
    )

    checked_constraints += 1

    if is_pe >= 0.5 and not has_mz_start:
        add_hard(
            code="REL_PE_FLAG_WITHOUT_MZ_START",
            message=(
                "A vector marked as PE must have the "
                "MZ start-byte signature."
            ),
            features=[
                "general_is_pe",
                "general_start_byte_0",
                "general_start_byte_1",
            ],
            values={
                "general_is_pe": is_pe,
                "start_byte_0": start_byte_0,
                "start_byte_1": start_byte_1,
            },
        )

    checked_constraints += 1

    if has_mz_start != has_mz_magic:
        add_hard(
            code="REL_MZ_START_DOS_MAGIC_DISAGREEMENT",
            message=(
                "The start-byte MZ signature and DOS "
                "e_magic field disagree."
            ),
            features=[
                "general_start_byte_0",
                "general_start_byte_1",
                "header_dos_e_magic",
            ],
            values={
                "start_byte_0": start_byte_0,
                "start_byte_1": start_byte_1,
                "header_dos_e_magic": dos_magic,
            },
        )

    # -------------------------------------------------------------
    # 3. Header and file-size relationships
    # -------------------------------------------------------------

    file_size = feature("file_size")
    e_lfanew = feature(
        "header_dos_e_lfanew"
    )
    size_of_headers = feature(
        "header_sizeof_headers"
    )
    size_of_image = feature(
        "header_sizeof_image"
    )
    entrypoint = feature(
        "header_entrypoint"
    )

    checked_constraints += 1

    if file_size > 0 and e_lfanew >= file_size:
        add_hard(
            code="REL_ELFANEW_OUTSIDE_FILE",
            message=(
                "The PE-header offset must lie inside "
                "the physical file."
            ),
            features=[
                "header_dos_e_lfanew",
                "file_size",
            ],
            values={
                "e_lfanew": e_lfanew,
                "file_size": file_size,
            },
        )

    checked_constraints += 1

    if (
        size_of_image > 0
        and size_of_headers > 0
        and size_of_image
        <= size_of_headers + tolerance
    ):
        add_hard(
            code="REL_IMAGE_NOT_LARGER_THAN_HEADERS",
            message=(
                "SizeOfImage must be larger than "
                "SizeOfHeaders."
            ),
            features=[
                "header_sizeof_image",
                "header_sizeof_headers",
            ],
            values={
                "size_of_image": size_of_image,
                "size_of_headers": size_of_headers,
            },
        )

    checked_constraints += 1

    if (
        size_of_image > 0
        and entrypoint >= size_of_image
    ):
        add_hard(
            code="REL_ENTRYPOINT_OUTSIDE_IMAGE",
            message=(
                "The entry-point RVA must lie inside "
                "the mapped image."
            ),
            features=[
                "header_entrypoint",
                "header_sizeof_image",
            ],
            values={
                "entrypoint": entrypoint,
                "size_of_image": size_of_image,
            },
        )

    # -------------------------------------------------------------
    # 4. Section relationships
    # -------------------------------------------------------------

    header_section_count = feature(
        "header_number_of_sections"
    )
    section_count = feature(
        "section_n_sections"
    )
    zero_size_sections = feature(
        "section_n_zero_size"
    )
    empty_name_sections = feature(
        "section_n_empty_name"
    )
    executable_sections = feature(
        "section_n_rx"
    )
    writable_sections = feature(
        "section_n_w"
    )

    section_min_entropy = feature(
        "section_min_entropy"
    )
    section_max_entropy = feature(
        "section_max_entropy"
    )

    section_min_size_ratio = feature(
        "section_min_size_ratio"
    )
    section_max_size_ratio = feature(
        "section_max_size_ratio"
    )

    section_min_vsize_ratio = feature(
        "section_min_vsize_ratio"
    )
    section_max_vsize_ratio = feature(
        "section_max_vsize_ratio"
    )

    checked_constraints += 1

    if not np.isclose(
        header_section_count,
        section_count,
        atol=tolerance,
        rtol=0.0,
    ):
        add_hard(
            code="REL_SECTION_COUNT_MISMATCH",
            message=(
                "The COFF-header section count must "
                "match the parsed section-summary count."
            ),
            features=[
                "header_number_of_sections",
                "section_n_sections",
            ],
            values={
                "header_count": header_section_count,
                "section_count": section_count,
            },
        )

    for feature_name, value in [
        (
            "section_n_zero_size",
            zero_size_sections,
        ),
        (
            "section_n_empty_name",
            empty_name_sections,
        ),
        (
            "section_n_rx",
            executable_sections,
        ),
        (
            "section_n_w",
            writable_sections,
        ),
    ]:
        checked_constraints += 1

        if value > section_count + tolerance:
            add_hard(
                code=(
                    "REL_SECTION_SUBCOUNT_"
                    "EXCEEDS_TOTAL"
                ),
                message=(
                    f"{feature_name} cannot exceed "
                    "the total number of sections."
                ),
                features=[
                    feature_name,
                    "section_n_sections",
                ],
                values={
                    feature_name: value,
                    "section_n_sections": (
                        section_count
                    ),
                },
            )

    checked_constraints += 1

    if (
        section_min_entropy
        > section_max_entropy + tolerance
    ):
        add_hard(
            code="REL_SECTION_ENTROPY_MIN_MAX",
            message=(
                "Minimum section entropy cannot exceed "
                "maximum section entropy."
            ),
            features=[
                "section_min_entropy",
                "section_max_entropy",
            ],
            values={
                "minimum": section_min_entropy,
                "maximum": section_max_entropy,
            },
        )

    checked_constraints += 1

    if (
        section_min_size_ratio
        > section_max_size_ratio + tolerance
    ):
        add_hard(
            code="REL_SECTION_SIZE_RATIO_MIN_MAX",
            message=(
                "Minimum section-size ratio cannot "
                "exceed maximum section-size ratio."
            ),
            features=[
                "section_min_size_ratio",
                "section_max_size_ratio",
            ],
            values={
                "minimum": section_min_size_ratio,
                "maximum": section_max_size_ratio,
            },
        )

    checked_constraints += 1

    if (
        section_min_vsize_ratio
        > section_max_vsize_ratio + tolerance
    ):
        add_hard(
            code="REL_SECTION_VSIZE_RATIO_MIN_MAX",
            message=(
                "Minimum virtual-size ratio cannot "
                "exceed maximum virtual-size ratio."
            ),
            features=[
                "section_min_vsize_ratio",
                "section_max_vsize_ratio",
            ],
            values={
                "minimum": section_min_vsize_ratio,
                "maximum": section_max_vsize_ratio,
            },
        )

    # -------------------------------------------------------------
    # 5. Overlay relationships
    # -------------------------------------------------------------

    if (
        "section_overlay_size" in IDX
        and "section_overlay_size_ratio" in IDX
    ):
        overlay_size = feature(
            "section_overlay_size"
        )
        overlay_ratio = feature(
            "section_overlay_size_ratio"
        )

        checked_constraints += 1

        if (
            overlay_size > tolerance
            and overlay_ratio <= tolerance
        ):
            add_warning(
                code=(
                    "REL_OVERLAY_SIZE_WITHOUT_RATIO"
                ),
                message=(
                    "A positive overlay size should "
                    "normally have a positive ratio."
                ),
                features=[
                    "section_overlay_size",
                    "section_overlay_size_ratio",
                ],
                values={
                    "overlay_size": overlay_size,
                    "overlay_ratio": overlay_ratio,
                },
            )

        checked_constraints += 1

        if (
            abs(overlay_size) <= tolerance
            and overlay_ratio > tolerance
        ):
            add_warning(
                code=(
                    "REL_OVERLAY_RATIO_WITHOUT_SIZE"
                ),
                message=(
                    "A positive overlay ratio is "
                    "inconsistent with zero overlay size."
                ),
                features=[
                    "section_overlay_size",
                    "section_overlay_size_ratio",
                ],
                values={
                    "overlay_size": overlay_size,
                    "overlay_ratio": overlay_ratio,
                },
            )

    # -------------------------------------------------------------
    # 6. Data-directory relationships
    # -------------------------------------------------------------

    for directory_name in DIR_ORDER:
        size, virtual_address = directory_values(
            directory_name
        )

        checked_constraints += 1

        if (
            abs(size) <= tolerance
            and virtual_address > tolerance
        ):
            add_warning(
                code=(
                    f"REL_DATADIR_{directory_name}_"
                    "VA_WITHOUT_SIZE"
                ),
                message=(
                    f"{directory_name} has a positive "
                    "virtual address but zero size."
                ),
                features=[
                    f"{directory_name}_size",
                    f"{directory_name}_virtual_address",
                ],
                values={
                    "size": size,
                    "virtual_address": (
                        virtual_address
                    ),
                },
            )

        checked_constraints += 1

        if (
            size > tolerance
            and abs(virtual_address) <= tolerance
            and directory_name not in LOW_RISK_DIRS
        ):
            add_warning(
                code=(
                    f"REL_DATADIR_{directory_name}_"
                    "SIZE_WITHOUT_VA"
                ),
                message=(
                    f"{directory_name} has positive "
                    "size but zero virtual address."
                ),
                features=[
                    f"{directory_name}_size",
                    f"{directory_name}_virtual_address",
                ],
                values={
                    "size": size,
                    "virtual_address": (
                        virtual_address
                    ),
                },
            )

        checked_constraints += 1

        if (
            size > tolerance
            and size < MIN_DIRECTORY_SIZE
        ):
            add_warning(
                code=(
                    f"REL_DATADIR_{directory_name}_"
                    "IMPLAUSIBLY_SMALL"
                ),
                message=(
                    f"{directory_name} is present but "
                    "smaller than the minimum expected "
                    "directory size."
                ),
                features=[
                    f"{directory_name}_size"
                ],
                values={
                    "size": size,
                    "minimum_size": (
                        MIN_DIRECTORY_SIZE
                    ),
                },
            )

        # SECURITY is a file-offset directory rather
        # than a normal RVA-based directory.
        if (
            directory_name != "SECURITY"
            and size > tolerance
            and virtual_address > tolerance
            and size_of_image > tolerance
        ):
            checked_constraints += 1

            if virtual_address >= size_of_image:
                add_hard(
                    code=(
                        f"REL_DATADIR_"
                        f"{directory_name}_"
                        "OUTSIDE_IMAGE"
                    ),
                    message=(
                        f"{directory_name} begins "
                        "outside SizeOfImage."
                    ),
                    features=[
                        f"{directory_name}_virtual_address",
                        "header_sizeof_image",
                    ],
                    values={
                        "virtual_address": (
                            virtual_address
                        ),
                        "size_of_image": (
                            size_of_image
                        ),
                    },
                )

            elif (
                virtual_address + size
                > size_of_image + tolerance
            ):
                add_hard(
                    code=(
                        f"REL_DATADIR_"
                        f"{directory_name}_"
                        "EXCEEDS_IMAGE"
                    ),
                    message=(
                        f"{directory_name} extends "
                        "beyond SizeOfImage."
                    ),
                    features=[
                        f"{directory_name}_size",
                        f"{directory_name}_virtual_address",
                        "header_sizeof_image",
                    ],
                    values={
                        "size": size,
                        "virtual_address": (
                            virtual_address
                        ),
                        "size_of_image": (
                            size_of_image
                        ),
                    },
                )

    # -------------------------------------------------------------
    # 7. Import relationships
    # -------------------------------------------------------------

    number_of_imports = feature(
        "imports_num_imports"
    )
    number_of_libraries = feature(
        "imports_num_libs"
    )

    checked_constraints += 1

    if (
        number_of_imports > tolerance
        and number_of_libraries <= tolerance
    ):
        add_hard(
            code="REL_IMPORTS_WITHOUT_LIBRARIES",
            message=(
                "A positive imported-function count "
                "requires at least one imported library."
            ),
            features=[
                "imports_num_imports",
                "imports_num_libs",
            ],
            values={
                "imports": number_of_imports,
                "libraries": number_of_libraries,
            },
        )

    checked_constraints += 1

    if (
        number_of_imports > tolerance
        and number_of_libraries
        > number_of_imports + tolerance
    ):
        add_warning(
            code="REL_MORE_LIBRARIES_THAN_IMPORTS",
            message=(
                "The number of imported libraries "
                "exceeds the number of imported functions."
            ),
            features=[
                "imports_num_imports",
                "imports_num_libs",
            ],
            values={
                "imports": number_of_imports,
                "libraries": number_of_libraries,
            },
        )

    checked_constraints += 1

    if (
        number_of_imports > tolerance
        and not directory_present("IMPORT")
    ):
        add_warning(
            code="REL_IMPORTS_WITHOUT_IMPORT_DIRECTORY",
            message=(
                "Imported functions are reported while "
                "the import directory is absent."
            ),
            features=[
                "imports_num_imports",
                "IMPORT_size",
                "IMPORT_virtual_address",
            ],
            values={
                "imports": number_of_imports,
            },
        )

    checked_constraints += 1

    if (
        directory_present("IMPORT")
        and number_of_imports <= tolerance
    ):
        add_warning(
            code="REL_IMPORT_DIRECTORY_WITHOUT_IMPORTS",
            message=(
                "The import directory is present but "
                "the imported-function count is zero."
            ),
            features=[
                "imports_num_imports",
                "IMPORT_size",
                "IMPORT_virtual_address",
            ],
            values={
                "imports": number_of_imports,
            },
        )

    # -------------------------------------------------------------
    # 8. Export relationships
    # -------------------------------------------------------------

    exports_count_index = (
        get_first_index_from_subrange(
            "exports",
            "pseudo_count",
        )
    )

    if exports_count_index is not None:
        export_count = float(
            x[exports_count_index]
        )

        checked_constraints += 1

        if (
            export_count > tolerance
            and not directory_present("EXPORT")
        ):
            add_warning(
                code=(
                    "REL_EXPORTS_WITHOUT_"
                    "EXPORT_DIRECTORY"
                ),
                message=(
                    "Export features are present while "
                    "the export directory is absent."
                ),
                features=[
                    "exports_pseudo_count",
                    "EXPORT_size",
                    "EXPORT_virtual_address",
                ],
                values={
                    "export_count": export_count,
                },
            )

        checked_constraints += 1

        if (
            directory_present("EXPORT")
            and export_count <= tolerance
        ):
            add_warning(
                code=(
                    "REL_EXPORT_DIRECTORY_WITHOUT_"
                    "EXPORTS"
                ),
                message=(
                    "The export directory is present "
                    "but no exports are represented."
                ),
                features=[
                    "exports_pseudo_count",
                    "EXPORT_size",
                    "EXPORT_virtual_address",
                ],
                values={
                    "export_count": export_count,
                },
            )

    # -------------------------------------------------------------
    # 9. Relocation relationships
    # -------------------------------------------------------------

    has_relocations = feature(
        "datadir_has_relocs"
    )

    has_dynamic_relocations = float(
        x[BLOCK["datadirectories"] + 33]
    )

    checked_constraints += 1

    if (
        has_dynamic_relocations >= 0.5
        and has_relocations < 0.5
    ):
        add_hard(
            code=(
                "REL_DYNAMIC_RELOCS_WITHOUT_RELOCS"
            ),
            message=(
                "Dynamic relocations imply the presence "
                "of relocations."
            ),
            features=[
                "datadir_has_relocs",
                "datadir_has_dynamic_relocs",
            ],
            values={
                "has_relocations": has_relocations,
                "has_dynamic_relocations": (
                    has_dynamic_relocations
                ),
            },
        )

    checked_constraints += 1

    if (
        has_relocations >= 0.5
        and not directory_present("BASERELOC")
    ):
        add_warning(
            code=(
                "REL_RELOC_FLAG_WITHOUT_"
                "BASERELOC_DIRECTORY"
            ),
            message=(
                "The relocation flag is set while the "
                "base-relocation directory is absent."
            ),
            features=[
                "datadir_has_relocs",
                "BASERELOC_size",
                "BASERELOC_virtual_address",
            ],
            values={
                "has_relocations": has_relocations,
            },
        )

    # -------------------------------------------------------------
    # 10. Authenticode relationships
    # -------------------------------------------------------------

    certificate_count_index = (
        get_first_index_from_subrange(
            "authenticode",
            "num_certs",
        )
    )

    if certificate_count_index is not None:
        certificate_count = float(
            x[certificate_count_index]
        )

        security_present = directory_present(
            "SECURITY"
        )

        checked_constraints += 1

        if (
            certificate_count > tolerance
            and not security_present
        ):
            add_warning(
                code=(
                    "REL_CERTIFICATES_WITHOUT_"
                    "SECURITY_DIRECTORY"
                ),
                message=(
                    "Authenticode certificates are "
                    "represented while the security "
                    "directory is absent."
                ),
                features=[
                    "authenticode_num_certs",
                    "SECURITY_size",
                    "SECURITY_virtual_address",
                ],
                values={
                    "certificate_count": (
                        certificate_count
                    ),
                },
            )

        checked_constraints += 1

        if (
            security_present
            and certificate_count <= tolerance
        ):
            add_warning(
                code=(
                    "REL_SECURITY_DIRECTORY_WITHOUT_"
                    "CERTIFICATES"
                ),
                message=(
                    "The security directory is present "
                    "but the Authenticode certificate "
                    "count is zero."
                ),
                features=[
                    "authenticode_num_certs",
                    "SECURITY_size",
                    "SECURITY_virtual_address",
                ],
                values={
                    "certificate_count": (
                        certificate_count
                    ),
                },
            )

    # -------------------------------------------------------------
    # 11. PE-warning count relationship
    # -------------------------------------------------------------

    warning_start = IDX["pewarnings_start"]

    warning_indicators = x[
        warning_start:warning_start + 87
    ]

    warning_count = feature(
        "pewarnings_count"
    )

    active_warning_count = float(
        np.sum(warning_indicators > 0.5)
    )

    checked_constraints += 1

    if (
        abs(
            warning_count
            - active_warning_count
        )
        > 1.5
    ):
        add_warning(
            code=(
                "REL_WARNING_COUNT_BLOCK_MISMATCH"
            ),
            message=(
                "The warning-count feature does not "
                "match the number of active warning "
                "indicators."
            ),
            features=[
                "pewarnings_count",
                "pewarnings_indicators",
            ],
            values={
                "warning_count": warning_count,
                "active_warning_count": (
                    active_warning_count
                ),
            },
        )

    hard_valid = len(hard_violations) == 0

    balanced_valid = (
        hard_valid
        and len(warnings) <= RELATIONAL_BALANCED_WARNING_THRESHOLD
    )

    strict_valid = (
        hard_valid
        and len(warnings) == 0
    )

    return {
        "constraint": "relational",
        "valid": hard_valid,
        "balanced_valid": balanced_valid,
        "strict_valid": strict_valid,
        "checked_constraints": checked_constraints,
        "hard_violation_count": len(
            hard_violations
        ),
        "warning_count": len(warnings),
        "violation_count": (
            len(hard_violations)
            + len(warnings)
        ),
        "hard_violations": hard_violations,
        "warnings": warnings,
    }


def _extract_rule_codes(fn, *, severity_map, directory_names=()):
    """Extract every literal or directory-templated report code from a validator.

    Only constant strings and explicit ``directory_name`` f-string placeholders
    are supported. Unknown code expressions fail closed rather than dropping
    rules silently. This is metadata introspection, never execution of AST text.
    """
    tree = ast.parse(inspect.getsource(fn))

    def render(node, directory):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            return ''.join(render(part, directory) for part in node.values)
        if isinstance(node, ast.FormattedValue):
            if isinstance(node.value, ast.Name) and node.value.id == 'directory_name':
                if directory is None:
                    raise ValueError('Directory template requires DIR_ORDER')
                return str(directory)
            raise ValueError('Unsupported dynamic rule code expression')
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return render(node.left, directory) + render(node.right, directory)
        raise ValueError(f'Unsupported rule code AST: {ast.dump(node)}')

    catalog = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id not in severity_map:
            continue
        code_kw = next((k.value for k in node.keywords if k.arg == 'code'), None)
        if code_kw is None:
            raise ValueError(f'Missing rule code at line {node.lineno}')
        is_template = any(
            isinstance(n, ast.Name) and n.id == 'directory_name'
            for n in ast.walk(code_kw)
        )
        for directory in (directory_names if is_template else (None,)):
            code = render(code_kw, directory)
            if directory == 'SECURITY' and code.endswith(('_OUTSIDE_IMAGE', '_EXCEEDS_IMAGE')):
                continue
            severity = severity_map[node.func.id]
            if code in catalog and catalog[code] != severity:
                raise ValueError(f'Inconsistent severities for {code}')
            catalog[code] = severity
    return catalog


def _rule_catalog():
    """Full inventory of BOTH manual validators, without heuristic truncation."""
    plaus = _extract_rule_codes(
        validate_plausibility_constraints,
        severity_map={'add_hard': 'hard', 'add_risk': 'risk',
                      'add_advisory': 'advisory'},
    )
    relational = _extract_rule_codes(
        validate_relational_constraints,
        severity_map={'add_hard': 'hard', 'add_warning': 'advisory'},
        directory_names=tuple(DIR_ORDER),
    )
    collisions = set(plaus) & set(relational)
    if collisions:
        raise RuntimeError(f'Overlapping manual validator codes: {sorted(collisions)}')
    return [
        {'code': code, 'severity': severity, 'original_family': family,
         'evaluator': evaluator}
        for family, evaluator, records in (
            ('relational', 'ember_v3_manual_relational', relational),
            ('plausibility', 'ember_v3_manual_plausibility', plaus),
        )
        for code, severity in sorted(records.items())
    ]


def evaluate_registered_predicates(vector: np.ndarray, specs, *, warnings_file=None):
    """Evaluate both exact manual validators once and dispatch by registered code.

    The relational validator can emit multiple violations with the same code
    (e.g. a subcount check for several different features). All are preserved.
    """
    from constraint_mining.schema import ConstraintSpec
    if warnings_file is not None:
        _initialize_warning_mappings(warnings_file)
    elif not WARNING_FEATURE_MAP:
        _initialize_warning_mappings(WARNINGS_FILE)
    rel_report = validate_relational_constraints(vector)
    plaus_report = validate_plausibility_constraints(vector)
    active = {}
    def gather(evaluator, report, field, severity):
        for item in report[field]:
            code = item['code']
            key = (evaluator, code)
            record = active.setdefault(key, {'triggered': True,
                                              'severity': severity, 'details': []})
            record['details'].append(item)

    gather('ember_v3_manual_relational', rel_report, 'hard_violations', 'hard')
    gather('ember_v3_manual_relational', rel_report, 'warnings', 'advisory')
    gather('ember_v3_manual_plausibility', plaus_report, 'hard_violations', 'hard')
    gather('ember_v3_manual_plausibility', plaus_report, 'risk_indicators', 'risk')
    gather('ember_v3_manual_plausibility', plaus_report, 'advisory_indicators', 'advisory')

    allowed = {'ember_v3_manual_relational', 'ember_v3_manual_plausibility'}
    registered = set()
    results = {}
    for spec in specs:
        if not isinstance(spec, ConstraintSpec) or spec.predicate is None:
            raise TypeError('Expected ConstraintSpec with PredicateSpec')
        evaluator, code = spec.predicate.evaluator, spec.predicate.rule_code
        if evaluator not in allowed:
            raise ValueError(f'Unregistered evaluator {evaluator}')
        key = (evaluator, code)
        if key in registered:
            raise ValueError(f'Duplicate registered predicate {key}')
        registered.add(key)
        results[code] = active.get(key, {
            'triggered': False, 'severity': spec.provenance['severity'],
            'details': [],
        })
    missing = set(active) - registered
    if missing:
        raise RuntimeError(f'Unregistered triggered rules: {sorted(missing)}')
    return {'rules': results, 'summary': {
        'relational': rel_report, 'plausibility': plaus_report,
    }}


def run(*, config: str, manifest: str | None = None, output_dir: str,
        warnings_file: str | None = None):
    """Save one schema-v2 catalog for *all* expert-defined PE checks."""
    del manifest  # Explicit domain knowledge, not dataset mining.
    from constraint_mining.schema import (
        ConstraintCatalog, ConstraintSpec, PredicateSpec, Applicability,
        Tolerance, make_constraint_id,
    )
    from constraint_mining.constraints.type_constraints import load_feature_names

    cfg = json.loads(Path(config).read_text(encoding='utf-8'))
    dimension = int(cfg['dimension'])
    if dimension != 2568:
        raise ValueError('Manual PE plausibility expects 2568 EMBER v3 features')
    names = load_feature_names(cfg.get('feature_names'), dimension)
    names_payload = json.dumps(names, ensure_ascii=False, separators=(',', ':'))
    schema_id = 'ordered_names_sha256:' + hashlib.sha256(
        names_payload.encode('utf-8')
    ).hexdigest()

    source = Path(warnings_file or cfg.get('plausibility_manual', {}).get(
        'warnings_file', WARNINGS_FILE
    )).expanduser()
    if not source.is_absolute():
        source = (Path.cwd() / source).resolve()
    _initialize_warning_mappings(source)

    rules = _rule_catalog()
    if not rules:
        raise RuntimeError('No manual PE rules found')
    src_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    specs = []
    for item in rules:
        code, severity, family, evaluator = (
            item['code'], item['severity'], item['original_family'], item['evaluator']
        )
        specs.append(ConstraintSpec(
            id=make_constraint_id('plausibility', {
                'registered_evaluator': evaluator, 'rule_code': code,
            }),
            category='plausibility',
            method='expert_defined',
            predicate=PredicateSpec(evaluator=evaluator, rule_code=code),
            applicability=Applicability(requires_original=False),
            tolerance=Tolerance(absolute=(RELATIONAL_TOLERANCE if family == 'relational'
                                         else PLAUSIBILITY_TOLERANCE), relative=0),
            enforcement='provisional',
            evidence={'validation_status': 'not_validated_in_this_stage'},
            provenance={
                'rule_code': code, 'original_family': family,
                'severity': severity, 'source': 'manual_pe_validator',
                'warnings_sha256': src_hash,
                'warning_patterns_file': str(source),
                'evaluation_policy': 'registered_python_evaluator',
            },
        ))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    catalog = ConstraintCatalog(
        feature_dimension=dimension,
        feature_schema_id=schema_id,
        constraints=specs,
        feature_names=tuple(names),
        representation='raw',
        metadata={
            'stage': 'plausibility', 'method': 'expert_defined',
            'contains_original_families': ['relational', 'plausibility'],
            'warnings_sha256': src_hash,
            'manual_relational_count': sum(r['original_family'] == 'relational' for r in rules),
            'manual_plausibility_count': sum(r['original_family'] == 'plausibility' for r in rules),
            'note': 'Registered exact Python predicates; not differentiable TabularBench ASTs. All provisional.',
        },
    )
    target = output / 'plausibility_constraints.json'
    catalog.save(target)
    loaded = ConstraintCatalog.load(target)
    if [r.id for r in loaded.constraints] != [r.id for r in specs]:
        raise RuntimeError('Combined manual plausibility round-trip mismatch')
    return specs


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--manifest')
    parser.add_argument('--out', required=True)
    parser.add_argument('--warnings-file')
    args = parser.parse_args()
    specs = run(config=args.config, manifest=args.manifest,
                output_dir=args.out, warnings_file=args.warnings_file)
    from collections import Counter
    count = Counter(s.provenance['original_family'] for s in specs)
    print(json.dumps({'constraints': len(specs), 'by_original_family': dict(count),
                      'catalog': str(Path(args.out) / 'plausibility_constraints.json')}, indent=2))


if __name__ == '__main__':
    main()
