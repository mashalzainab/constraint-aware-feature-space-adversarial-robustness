import settings


DIM = settings.DIM_V2

# ============================================================
# EMBER v2 processed-vector layout
#
# PEFeatureExtractor(feature_version=2) concatenates features in this order:
#   histogram         256
#   byteentropy       256
#   strings           104
#   general            10
#   header             62
#   section           255
#   imports          1280
#   exports           128
#   datadirectories    30
# Total:             2381
# ============================================================

BLOCK = {
    "histogram": 0,
    "byteentropy": 256,
    "strings": 512,
    "general": 616,
    "header": 626,
    "section": 688,
    "imports": 943,
    "exports": 2223,
    "datadirectories": 2351,
}


FEATURE_GROUPS = {
    "histogram": (0, 256),
    "byteentropy": (256, 512),
    "strings": (512, 616),
    "general": (616, 626),
    "header": (626, 688),
    "section": (688, 943),
    "imports": (943, 2223),
    "exports": (2223, 2351),
    "datadirectories": (2351, 2381),
}


# Named indices are included only for directly interpretable scalar features.
# Hashed header/import/export/section components do not have stable semantic
# indices for individual original fields.
IDX = {
    # GeneralFileInfo: 616-625
    "file_size": 616,
    "general_vsize": 617,
    "general_has_debug": 618,
    "general_num_exports": 619,
    "general_num_imports": 620,
    "general_has_relocations": 621,
    "general_has_resources": 622,
    "general_has_signature": 623,
    "general_has_tls": 624,
    "general_num_symbols": 625,

    # HeaderFileInfo: timestamp is the only non-hashed leading feature.
    "header_timestamp": 626,

    # Header scalar tail: 677-687
    "header_major_image_version": 677,
    "header_minor_image_version": 678,
    "header_major_linker_version": 679,
    "header_minor_linker_version": 680,
    "header_major_os_version": 681,
    "header_minor_os_version": 682,
    "header_major_subsystem_version": 683,
    "header_minor_subsystem_version": 684,
    "header_sizeof_code": 685,
    "header_sizeof_headers": 686,
    "header_sizeof_heap_commit": 687,

    # SectionInfo: five directly interpretable counters.
    "section_n_sections": 688,
    "section_n_zero_size": 689,
    "section_n_empty_name": 690,
    "section_n_rx": 691,
    "section_n_w": 692,
}


SUBRANGES = {
    "histogram": {
        "bins": (0, 256),
    },
    "byteentropy": {
        "bins": (256, 512),
    },
    "strings": {
        "numstrings": (512, 513),
        "avlength": (513, 514),
        "printables": (514, 515),
        "printabledist": (515, 611),
        "entropy": (611, 612),
        "paths": (612, 613),
        "urls": (613, 614),
        "registry": (614, 615),
        "mz_count": (615, 616),
        "regex_counts": (612, 616),
    },
    "general": {
        "size": (616, 617),
        "vsize": (617, 618),
        "flags_and_counts": (618, 626),
    },
    "header": {
        "timestamp": (626, 627),
        "machine_hashed": (627, 637),
        "coff_characteristics_hashed": (637, 647),
        "subsystem_hashed": (647, 657),
        "dll_characteristics_hashed": (657, 667),
        "magic_hashed": (667, 677),
        "scalar_fields": (677, 688),
    },
    "section": {
        "general": (688, 693),
        "sizes_hashed": (693, 743),
        "entropy_hashed": (743, 793),
        "vsize_hashed": (793, 843),
        "entry_name_hashed": (843, 893),
        "entry_characteristics_hashed": (893, 943),
    },
    "imports": {
        "libraries_hashed": (943, 1199),
        "functions_hashed": (1199, 2223),
    },
    "exports": {
        "exports_hashed": (2223, 2351),
    },
    "datadirectories": {
        "size_va_pairs": (2351, 2381),
    },
}


# DataDirectories contains 15 (size, RVA) pairs in the extractor's fixed order.
DIR = {
    "EXPORT": (2351, 2352),
    "IMPORT": (2353, 2354),
    "RESOURCE": (2355, 2356),
    "EXCEPTION": (2357, 2358),
    "SECURITY": (2359, 2360),
    "BASERELOC": (2361, 2362),
    "DEBUG": (2363, 2364),
    "ARCHITECTURE": (2365, 2366),
    "GLOBALPTR": (2367, 2368),
    "TLS": (2369, 2370),
    "LOAD_CONFIG": (2371, 2372),
    "BOUND_IMPORT": (2373, 2374),
    "IAT": (2375, 2376),
    "DELAY_IMPORT": (2377, 2378),
    "COM_DESCRIPTOR": (2379, 2380),
}

DIR_ORDER = [
    "EXPORT",
    "IMPORT",
    "RESOURCE",
    "EXCEPTION",
    "SECURITY",
    "BASERELOC",
    "DEBUG",
    "ARCHITECTURE",
    "GLOBALPTR",
    "TLS",
    "LOAD_CONFIG",
    "BOUND_IMPORT",
    "IAT",
    "DELAY_IMPORT",
    "COM_DESCRIPTOR",
]

CRITICAL_DIRS = {
    "IMPORT",
    "BASERELOC",
    "TLS",
    "IAT",
    "DELAY_IMPORT",
    "COM_DESCRIPTOR",
}

LOW_RISK_DIRS = {
    "SECURITY",
    "ARCHITECTURE",
    "GLOBALPTR",
}


HIST_RANGE = slice(*FEATURE_GROUPS["histogram"])
BYTEENTROPY_RANGE = slice(*FEATURE_GROUPS["byteentropy"])

# EMBER v2 has no PE-warning feature block.
WARNING_RANGE = slice(DIM, DIM)
WARNING_BOOL_IDXS = []

# Direct binary indicators present in GeneralFileInfo.
BINARY_IDXS = [
    IDX["general_has_debug"],
    IDX["general_has_relocations"],
    IDX["general_has_resources"],
    IDX["general_has_signature"],
    IDX["general_has_tls"],
]

# Integer-valued, directly interpretable scalar features. Hashed features are
# deliberately excluded even when their outputs happen to be integer-valued.
INTEGER_IDXS = [
    IDX["file_size"],
    IDX["general_vsize"],
    IDX["general_num_exports"],
    IDX["general_num_imports"],
    IDX["general_num_symbols"],
    IDX["header_timestamp"],
    IDX["header_major_image_version"],
    IDX["header_minor_image_version"],
    IDX["header_major_linker_version"],
    IDX["header_minor_linker_version"],
    IDX["header_major_os_version"],
    IDX["header_minor_os_version"],
    IDX["header_major_subsystem_version"],
    IDX["header_minor_subsystem_version"],
    IDX["header_sizeof_code"],
    IDX["header_sizeof_headers"],
    IDX["header_sizeof_heap_commit"],
    IDX["section_n_sections"],
    IDX["section_n_zero_size"],
    IDX["section_n_empty_name"],
    IDX["section_n_rx"],
    IDX["section_n_w"],
]

for _size_idx, _va_idx in DIR.values():
    INTEGER_IDXS.extend([_size_idx, _va_idx])

INTEGER_IDXS = sorted(set(INTEGER_IDXS))


# Unlike EMBER v3, the v2 processed vector does not expose is_pe, DOS magic,
# machine, subsystem, or start bytes as direct scalar features. Machine,
# subsystem, magic, and characteristics are feature-hashed. Therefore there is
# no exact v2 equivalent of the original v3 identity-level IMMUTABLE_IDXS list.
# Keep only directly represented structural indicators that should not be
# changed independently in feature space.
IMMUTABLE_IDXS = sorted({
    IDX["general_vsize"],
    IDX["general_has_debug"],
    IDX["general_has_relocations"],
    IDX["general_has_resources"],
    IDX["general_has_signature"],
    IDX["general_has_tls"],
    IDX["general_num_symbols"],
})


IMMUTABLE_GROUPS = [
    "general",
    "header",
    "datadirectories",
    # Problem-space attacks in the current threat model do not directly edit
    # imports or exports.
    "imports",
    "exports",
]

MUTABLE_GROUPS = [
    "histogram",
    "byteentropy",
    "strings",
    "section",
]


# Fail early if the hard-coded layout drifts from the extractor definition.
assert FEATURE_GROUPS["datadirectories"][1] == DIM
assert all(0 <= i < DIM for i in BINARY_IDXS)
assert all(0 <= i < DIM for i in INTEGER_IDXS)
assert all(0 <= i < DIM for i in IMMUTABLE_IDXS)