import settings


DIM = settings.DIM_V3

BLOCK = {
    "general": 0,
    "histogram": 7,
    "byteentropy": 263,
    "strings": 519,
    "header": 696,
    "section": 770,
    "imports": 994,
    "exports": 2276,
    "datadirectories": 2405,
    "richheader": 2439,
    "authenticode": 2472,
    "pefilewarnings": 2480,
}



# ============================================================
# EMBER 2024 v3 processed-vector index map
# Hardcoded from feature_map.csv
# ============================================================

IDX = {
    # -------------------------
    # GeneralFileInfo: indices 0-6
    # -------------------------
    "file_size": 0,
    "file_entropy": 1,
    "general_is_pe": 2,
    "general_start_byte_0": 3,
    "general_start_byte_1": 4,
    "general_start_byte_2": 5,
    "general_start_byte_3": 6,

    # -------------------------
    # HeaderFileInfo: indices 696-769
    # -------------------------
    "header_timestamp": 696,
    "header_number_of_sections": 697,
    "header_number_of_symbols": 698,
    "header_sizeof_optional_header": 699,
    "header_pointer_to_symbol_table": 700,
    "header_machine": 701,
    "header_subsystem": 702,

    "header_major_image_version": 703,
    "header_minor_image_version": 704,
    "header_major_linker_version": 705,
    "header_minor_linker_version": 706,
    "header_major_os_version": 707,
    "header_minor_os_version": 708,
    "header_major_subsystem_version": 709,
    "header_minor_subsystem_version": 710,

    "header_sizeof_code": 711,
    "header_sizeof_headers": 712,
    "header_sizeof_image": 713,
    "header_sizeof_initialized_data": 714,
    "header_sizeof_uninitialized_data": 715,
    "header_sizeof_stack_reserve": 716,
    "header_sizeof_stack_commit": 717,
    "header_sizeof_heap_reserve": 718,
    "header_sizeof_heap_commit": 719,
    "header_entrypoint": 720,
    "header_base_of_code": 721,
    "header_image_base": 722,
    "header_section_alignment": 723,
    "header_checksum": 724,
    "header_num_rva": 725,

    # COFF characteristics: 726-741
    "header_coff_RELOCS_STRIPPED": 726,
    "header_coff_EXECUTABLE_IMAGE": 727,
    "header_coff_LINE_NUMS_STRIPPED": 728,
    "header_coff_LOCAL_SYMS_STRIPPED": 729,
    "header_coff_AGGRESIVE_WS_TRIM": 730,
    "header_coff_LARGE_ADDRESS_AWARE": 731,
    "header_coff_16BIT_MACHINE": 732,
    "header_coff_BYTES_REVERSED_LO": 733,
    "header_coff_32BIT_MACHINE": 734,
    "header_coff_DEBUG_STRIPPED": 735,
    "header_coff_REMOVABLE_RUN_FROM_SWAP": 736,
    "header_coff_NET_RUN_FROM_SWAP": 737,
    "header_coff_SYSTEM": 738,
    "header_coff_DLL": 739,
    "header_coff_UP_SYSTEM_ONLY": 740,
    "header_coff_BYTES_REVERSED_HI": 741,

    # DLL characteristics: 742-752
    "header_dll_HIGH_ENTROPY_VA": 742,
    "header_dll_DYNAMIC_BASE": 743,
    "header_dll_FORCE_INTEGRITY": 744,
    "header_dll_NX_COMPAT": 745,
    "header_dll_NO_ISOLATION": 746,
    "header_dll_NO_SEH": 747,
    "header_dll_NO_BIND": 748,
    "header_dll_APPCONTAINER": 749,
    "header_dll_WDM_DRIVER": 750,
    "header_dll_GUARD_CF": 751,
    "header_dll_TERMINAL_SERVER_AWARE": 752,

    # DOS header fields: 753-769
    "header_dos_e_magic": 753,
    "header_dos_e_cblp": 754,
    "header_dos_e_cp": 755,
    "header_dos_e_crlc": 756,
    "header_dos_e_cparhdr": 757,
    "header_dos_e_minalloc": 758,
    "header_dos_e_maxalloc": 759,
    "header_dos_e_ss": 760,
    "header_dos_e_sp": 761,
    "header_dos_e_csum": 762,
    "header_dos_e_ip": 763,
    "header_dos_e_cs": 764,
    "header_dos_e_lfarlc": 765,
    "header_dos_e_ovno": 766,
    "header_dos_e_oemid": 767,
    "header_dos_e_oeminfo": 768,
    "header_dos_e_lfanew": 769,

    # -------------------------
    # SectionInfo: first 11 interpretable section features
    # indices 770-780
    # -------------------------
    "section_n_sections": 770,
    "section_n_zero_size": 771,
    "section_n_empty_name": 772,
    "section_n_rx": 773,
    "section_n_w": 774,
    "section_max_entropy": 775,
    "section_min_entropy": 776,
    "section_max_size_ratio": 777,
    "section_min_size_ratio": 778,
    "section_max_vsize_ratio": 779,
    "section_min_vsize_ratio": 780,

    # Overlay features are the last 3 of SectionInfo.
    # SectionInfo starts at 770 and has dim 224, so section ends at 993.
    "section_overlay_size": 991,
    "section_overlay_size_ratio": 992,
    "section_overlay_entropy": 993,

    # -------------------------
    # ImportsInfo: indices 994-2275
    # First two are count features.
    # -------------------------
    "imports_num_imports": 994,
    "imports_num_libs": 995,

    # -------------------------
    # DataDirectories: indices 2405-2438
    # -------------------------
    "datadir_has_relocs": 2437,
    "datadir_has_dynamic_relocs": 2438,

    # -------------------------
    # PEFormatWarnings: indices 2480-2567
    # warning_87 is the warning count.
    # -------------------------
    "pewarnings_start": 2480,
    "pewarnings_count": 2567,

}


SUBRANGES = {
    # General
    "general": {
        "file_size": (0, 1),
        "file_entropy": (1, 2),
        "is_pe": (2, 3),
        "start_bytes": (3, 7),
    },

    # Byte histogram
    "histogram": {
        "bins": (7, 263),
    },

    # Byte entropy histogram
    "byteentropy": {
        "bins": (263, 519),
    },

    # Strings: 5 + 96 + 76
    "strings": {
        "numstrings": (519, 520),
        "avlength": (520, 521),
        "printables": (521, 522),
        "printabledist": (522, 618),
        "entropy": (618, 619),
        "regex_counts": (619, 696),
    },

    # Header
    "header": {
        "core": (696, 726),
        "coff_flags": (726, 742),
        "dll_flags": (742, 753),
        "dos_fields": (753, 770),
    },

    # Sections: 11 + 50 + 50 + 50 + 50 + 10 + 3
    "section": {
        "general": (770, 781),
        "sizes_hashed": (781, 831),
        "vsize_hashed": (831, 881),
        "entropy_hashed": (881, 931),
        "characteristics_hashed": (931, 981),
        "entry_name_hashed": (981, 991),
        "overlay": (991, 994),
    },

    # Imports: 2 + 256 + 1024
    "imports": {
        "counts": (994, 996),
        "libraries_hashed": (996, 1252),
        "functions_hashed": (1252, 2276),
    },

    # Exports: 1 + 128
    "exports": {
        "pseudo_count": (2276, 2277),
        "exports_hashed": (2277, 2405),
    },

    # Data directories: 16*2 + 2
    "datadirectories": {
        "size_va_pairs": (2405, 2437),
        "flags": (2437, 2439),
    },

    # Rich header: 1 + 32
    "richheader": {
        "num_pairs": (2439, 2440),
        "hashed_pairs": (2440, 2472),
    },

    # Authenticode
    "authenticode": {
        "num_certs": (2472, 2473),
        "flags": (2473, 2477),
        "chain_max_depth": (2477, 2478),
        "latest_signing_time": (2478, 2479),
        "signing_time_diff": (2479, 2480),
    },

    # Warnings
    "pefilewarnings": {
        "warning_indicators": (2480, 2567),
        "warning_count": (2567, 2568),
    },
}


DIR = {
    "EXPORT": (2405, 2406),
    "IMPORT": (2407, 2408),
    "RESOURCE": (2409, 2410),
    "EXCEPTION": (2411, 2412),
    "SECURITY": (2413, 2414),
    "BASERELOC": (2415, 2416),
    "DEBUG": (2417, 2418),
    "COPYRIGHT": (2419, 2420),
    "GLOBALPTR": (2421, 2422),
    "TLS": (2423, 2424),
    "LOAD_CONFIG": (2425, 2426),
    "BOUND_IMPORT": (2427, 2428),
    "IAT": (2429, 2430),
    "DELAY_IMPORT": (2431, 2432),
    "COM_DESCRIPTOR": (2433, 2434),
    "RESERVED": (2435, 2436),
}



DIR_ORDER = [
    "EXPORT",
    "IMPORT",
    "RESOURCE",
    "EXCEPTION",
    "SECURITY",
    "BASERELOC",
    "DEBUG",
    "COPYRIGHT",
    "GLOBALPTR",
    "TLS",
    "LOAD_CONFIG",
    "BOUND_IMPORT",
    "IAT",
    "DELAY_IMPORT",
    "COM_DESCRIPTOR",
    "RESERVED",
]

## OR 
# DIR_ORDER = list(DIR.keys())


CRITICAL_DIRS = {"IMPORT", "BASERELOC", "TLS", "IAT", "DELAY_IMPORT", "COM_DESCRIPTOR"}
LOW_RISK_DIRS = {"SECURITY", "COPYRIGHT", "GLOBALPTR", "RESERVED"}



HIST_RANGE = slice(7, 263)
BYTEENTROPY_RANGE = slice(263, 519)
WARNING_RANGE = slice(2480, 2567)

COFF_BOOL_IDXS = list(range(726, 742))
DLL_BOOL_IDXS = list(range(742, 753))
WARNING_BOOL_IDXS = list(range(2480, 2567))
BINARY_IDXS = [IDX["general_is_pe"], IDX["datadir_has_relocs"], IDX["datadir_has_dynamic_relocs"]] + COFF_BOOL_IDXS + DLL_BOOL_IDXS + WARNING_BOOL_IDXS

INTEGER_IDXS = [
    IDX["file_size"],
    IDX["general_start_byte_0"], 
    IDX["general_start_byte_1"], 
    IDX["general_start_byte_2"], 
    IDX["general_start_byte_3"],
    IDX["header_number_of_sections"], 
    IDX["header_number_of_symbols"], 
    IDX["header_sizeof_optional_header"],
    IDX["header_sizeof_headers"], 
    IDX["header_sizeof_image"], 
    IDX["header_sizeof_code"],
    IDX["header_sizeof_initialized_data"], 
    IDX["header_sizeof_uninitialized_data"],
    IDX["header_entrypoint"], 
    IDX["header_base_of_code"], 
    IDX["header_section_alignment"], 
    IDX["header_num_rva"],
    IDX["header_dos_e_magic"], 
    IDX["header_dos_e_lfanew"],
    IDX["section_n_sections"], 
    IDX["section_n_zero_size"], 
    IDX["section_n_empty_name"], 
    IDX["section_n_rx"], 
    IDX["section_n_w"],
    IDX["section_overlay_size"],
    IDX["imports_num_imports"], 
    IDX["imports_num_libs"],
    IDX["pewarnings_count"],
]

for _name, (_s, _va) in DIR.items():
    INTEGER_IDXS.extend([_s, _va])

# Preserve these exactly from the original malware vector.
# They define PE identity and parser-level consistency. Changing them in feature
# space is usually unrealistic.
IMMUTABLE_IDXS = sorted(set([
    IDX["general_is_pe"],
    IDX["general_start_byte_0"], IDX["general_start_byte_1"], IDX["general_start_byte_2"], IDX["general_start_byte_3"],
    IDX["header_machine"], IDX["header_subsystem"],
    IDX["header_dos_e_magic"], IDX["header_dos_e_lfanew"],
    IDX["header_sizeof_optional_header"],
]))



FEATURE_GROUPS = {
    "general": (0, 7),
    "histogram": (7, 263),
    "byteentropy": (263, 519),
    "strings": (519, 696),
    "header": (696, 770),
    "section": (770, 994),
    "imports": (994, 2276),
    "exports": (2276, 2405),
    "datadirectories": (2405, 2439),
    "richheader": (2439, 2472),
    "authenticode": (2472, 2480),
    "pefilewarnings": (2480, 2568),
}


IMMUTABLE_GROUPS = [
    "general",
    "header",
    "datadirectories",
    "richheader",
    "authenticode",
    "pefilewarnings", 
    # Adding these two here because of problem space attacks do not change these 
    "imports",
    "exports",
]

MUTABLE_GROUPS = [
    "histogram",
    "byteentropy",
    "strings", 
    # Adding this here because section features are often easily changed by adding new sections, and we want to allow that in the attack 
    "section", 

] 


