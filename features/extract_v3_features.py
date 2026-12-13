import os
import json
import numpy as np
from pathlib import Path
import shutil
import hashlib
import csv 
import re
from datetime import datetime
import tlsh
import pandas as pd

# import your extractor
# ---------------------------------------------------------------------
from features.ember_v3_features import PEFeatureExtractor  


def str_to_bool(value):
    """
    Allows command-line values like:
    true, false, yes, no, 1, 0
    """
    if isinstance(value, bool):
        return value

    value = value.lower().strip()

    if value in {"true", "1", "yes", "y"}:
        return True

    if value in {"false", "0", "no", "n"}:
        return False

    raise ValueError(f"Invalid boolean value: {value}")


def compute_hashes(bytez):
    hashes = {
        "md5": hashlib.md5(bytez).hexdigest(),
        "sha1": hashlib.sha1(bytez).hexdigest(),
    }

    try:
        hashes["tlsh"] = tlsh.hash(bytez) if len(bytez) > 50 else None
    except Exception:
        hashes["tlsh"] = None

    return hashes


def parse_timestamp(ts):
    if not ts:
        return None

    ts = str(ts).strip()

    if ts == "":
        return None

    # If already UNIX timestamp
    if ts.isdigit():
        return int(ts)

    # Fix timezone: -05 -> -05:00
    ts = re.sub(r"([+-]\d{2})$", r"\1:00", ts)

    # Fix microseconds: ensure 6 digits
    ts = re.sub(
        r"\.(\d{1,6})",
        lambda m: "." + m.group(1).ljust(6, "0"),
        ts,
    )

    try:
        return int(datetime.fromisoformat(ts).timestamp())
    except Exception as e:
        print(f"[BAD DATE] {ts} → {e}")
        return None


def safe_get(row, key, default=None):
    value = row.get(key, default)

    if value == "":
        return default

    return value


def safe_float(value):
    if value is None or value == "":
        return None

    try:
        return float(value)
    except Exception:
        return None


def load_metadata(csv_path):
    """
    Load optional metadata from CSV.

    Expected useful columns:
      id
      list
      submitted
      md5
      sha1
      sha256

    If some optional columns are missing, the code will not crash.
    """
    csv_path = Path(csv_path)

    if not csv_path.exists():
        print(f"[METADATA] CSV not found: {csv_path}")
        return None

    metadata = {}

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        if "id" not in reader.fieldnames:
            raise ValueError("Metadata CSV must contain an 'id' column.")

        for row in reader:
            file_id = row["id"]

            if file_id is None or file_id == "":
                continue

            file_id = str(file_id).strip()

            # Label mapping
            # Whitelist -> benign -> 0
            # everything else -> malware -> 1
            list_value = safe_get(row, "list", "")
            label = None

            if list_value:
                label = 0 if list_value == "Whitelist" else 1

            timestamp = parse_timestamp(safe_get(row, "submitted"))

            metadata[file_id] = {
                "label": label,
                "first_submission_date": timestamp,
                "md5": safe_get(row, "md5"),
                "sha1": safe_get(row, "sha1"),
                "sha256": safe_get(row, "sha256"),
                "family": safe_get(row, "family"),
                "family_confidence": safe_float(safe_get(row, "family_confidence")),
                "detection_ratio": safe_get(row, "detection_ratio"),
                "file_type": safe_get(row, "file_type"),
            }

    print(f"[METADATA] Loaded {len(metadata)} rows from {csv_path}")
    return metadata 


def load_metadata_if_available(metadata_csv):
    """
    Load metadata only if a CSV path is provided and exists.

    Returns
    -------
    dict or None
    """
    if metadata_csv is None:
        print("[METADATA] No CSV given. Continuing without metadata.")
        return None

    metadata_csv = Path(metadata_csv)

    if not metadata_csv.exists():
        print(f"[METADATA] CSV does not exist: {metadata_csv}")
        print("[METADATA] Continuing without metadata.")
        return None

    return load_metadata(metadata_csv)

def transform_to_target_schema(raw, include_json_vectors=True):
    record = {
        "sha256": raw.get("sha256"),

        "md5": None,
        "sha1": None,
        "tlsh": None,
        "first_submission_date": None,
        "last_analysis_date": None,
        "detection_ratio": None,
        "label": None,
        "file_type": None,
        "family": None,
        "family_confidence": None,
        "behavior": [],
        "file_property": [],
        "packer": [],
        "exploit": [],
        "group": [],
        "week_id": None,
        "caps": [],
        "ttps": [],
        "mbc": [],
    }

    if include_json_vectors:
        for key in [
            "general",
            "histogram",
            "byteentropy",
            "strings",
            "header",
            "section",
            "imports",
            "exports",
            "datadirectories",
            "richheader",
            "authenticode",
            "pefilewarnings",
        ]:
            record[key] = raw.get(key)

    return record



def extract_from_folder2(
    input_dir,
    output_dir,
    save_npy=True,
    include_json_vectors=True,
    metadata_csv=None,
    prefix="",
):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    extractor = PEFeatureExtractor()

    json_path = output_dir / f"{prefix}_features.jsonl"

    metadata_lookup = load_metadata_if_available(metadata_csv)

    if save_npy:
        npy_path = output_dir / f"{prefix}_features.npy"
        sha_path = output_dir / f"{prefix}_sha256.npy"
        feature_vectors = []
        sha256_list = []
    else:
        feature_vectors = None
        sha256_list = None

    count = 0
    success_count = 0
    error_count = 0

    with open(json_path, "w", encoding="utf-8") as jf:
        for file_path in input_dir.rglob("*"):
            if not is_pe_file(file_path):
                continue

            count += 1
            print(f"Processing file {count}: {file_path.name}")

            try:
                with open(file_path, "rb") as f:
                    bytez = f.read()

                # -------------------------
                # Raw feature extraction
                # -------------------------
                raw = safe_raw_features(
                    extractor=extractor,
                    bytez=bytez,
                    file_name=file_path.name,
                )
                #print(raw)

                raw["file_name"] = file_path.name
                raw["file_path"] = str(file_path)

                # -------------------------
                # Optional vector extraction
                # -------------------------
                if save_npy:
                    vec = safe_vector(extractor, raw)

                # -------------------------
                # Convert to target JSON schema
                # -------------------------
                record = transform_to_target_schema(
                    raw,
                    include_json_vectors=include_json_vectors,
                )

                record["file_name"] = file_path.name
                record["file_path"] = str(file_path)

                # -------------------------
                # Compute hashes from bytes
                # -------------------------
                byte_hashes = compute_hashes(bytez)
                record["md5"] = byte_hashes.get("md5")
                record["sha1"] = byte_hashes.get("sha1")
                record["tlsh"] = byte_hashes.get("tlsh")

                # -------------------------
                # Optional CSV metadata enrichment
                # -------------------------
                record = enrich_with_metadata(
                    record=record,
                    file_path=file_path,
                    metadata_lookup=metadata_lookup,
                )

                # -------------------------
                # Compute week_id if first_submission_date exists
                # -------------------------
                if record.get("first_submission_date") is not None:
                    record["week_id"] = datetime.fromtimestamp(
                        record["first_submission_date"]
                    ).isocalendar().week
                else:
                    record["week_id"] = None


                #print(record)
                # -------------------------
                # Write JSONL
                # -------------------------
                jf.write(json.dumps(record) + "\n")

                # -------------------------
                # Store vector if requested
                # -------------------------
                if save_npy:
                    feature_vectors.append(vec)
                    sha256_list.append(record.get("sha256"))

                success_count += 1
                print(f"[OK] {file_path.name}")

            except Exception as e:
                error_count += 1
                print(f"[ERROR] {file_path}: {e}")
                continue

    if save_npy:
        if len(feature_vectors) > 0:
            X = np.vstack(feature_vectors)
            sha256_arr = np.array(sha256_list)

            np.save(npy_path, X)
            np.save(sha_path, sha256_arr)

            print(f"Saved NPY: {npy_path}")
            print(f"Saved SHA: {sha_path}")
            print(f"Shape: {X.shape}")
        else:
            print("[WARN] save_npy=True but no vectors were created.")

    print("\nDONE")
    print(f"Saved JSONL: {json_path}")
    print(f"Total files seen: {count}")
    print(f"Successful: {success_count}")
    print(f"Errors: {error_count}")





def extract_from_csv(
    csv_path,
    output_dir,
    save_npy=True,
    include_json_vectors=True,
    metadata_csv=None,
    prefix="",
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    extractor = PEFeatureExtractor()

    json_path = output_dir / f"{prefix}_features.jsonl"

    metadata_lookup = load_metadata_if_available(metadata_csv)

    if save_npy:
        npy_path = output_dir / f"{prefix}_features.npy"
        sha_path = output_dir / f"{prefix}_sha256.npy"
        feature_vectors = []
        sha256_list = []
    else:
        feature_vectors = None
        sha256_list = None

    # ✅ Load CSV
    df = pd.read_csv(csv_path)

    count = 0
    success_count = 0
    error_count = 0
    ALTERNATIVE_EXTS = [".exe", ".bin", ".dll"]  # extend if needed


    with open(json_path, "w", encoding="utf-8") as jf:
        for _, row in df.iterrows():

            original_path = Path(row["sha256_original"])

            file_path = None

            # 1️⃣ Check if original exists
            if original_path.exists():
                file_path = original_path
            else:
                # 2️⃣ Try alternative extensions
                base = original_path.with_suffix("")  # remove extension

                for ext in ALTERNATIVE_EXTS:
                    candidate = base.with_suffix(ext)
                    if candidate.exists():
                        file_path = candidate
                        print(f"[FIXED] Found with different extension: {candidate}")
                        break

            # 3️⃣ If still not found → skip
            if file_path is None:
                print(f"[SKIP] File not found: {original_path}")
                continue

            # 4️⃣ Check PE
            if not is_pe_file(file_path):
                continue

            count += 1
            print(f"Processing file {count}: {file_path.name}") 


    # with open(json_path, "w", encoding="utf-8") as jf:
    #     for _, row in df.iterrows():

    #         file_path = Path(row["sha256_original"])   # key change

    #         if not file_path.exists():
    #             print(f"[SKIP] File not found: {file_path}")
    #             continue

    #         if not is_pe_file(file_path):
    #             continue

    #         count += 1
    #         print(f"Processing file {count}: {file_path.name}")

            try:
                with open(file_path, "rb") as f:
                    bytez = f.read()

                # -------------------------
                # Raw feature extraction
                # -------------------------
                raw = safe_raw_features(
                    extractor=extractor,
                    bytez=bytez,
                    file_name=file_path.name,
                )

                raw["file_name"] = file_path.name
                raw["file_path"] = str(file_path)

                # -------------------------
                # Vector extraction
                # -------------------------
                if save_npy:
                    vec = safe_vector(extractor, raw)

                # -------------------------
                # Transform schema
                # -------------------------
                record = transform_to_target_schema(
                    raw,
                    include_json_vectors=include_json_vectors,
                )

                record["file_name"] = file_path.name
                record["file_path"] = str(file_path)

                # -------------------------
                # Hashes
                # -------------------------
                byte_hashes = compute_hashes(bytez)
                record["md5"] = byte_hashes.get("md5")
                record["sha1"] = byte_hashes.get("sha1")
                record["tlsh"] = byte_hashes.get("tlsh")

                # -------------------------
                # Metadata enrichment
                # -------------------------
                record = enrich_with_metadata(
                    record=record,
                    file_path=file_path,
                    metadata_lookup=metadata_lookup,
                )

                # -------------------------
                # Week ID
                # -------------------------
                if record.get("first_submission_date") is not None:
                    record["week_id"] = datetime.fromtimestamp(
                        record["first_submission_date"]
                    ).isocalendar().week
                else:
                    record["week_id"] = None

                # -------------------------
                # Write JSONL
                # -------------------------
                jf.write(json.dumps(record) + "\n")

                # -------------------------
                # Save vectors
                # -------------------------
                if save_npy:
                    feature_vectors.append(vec)
                    sha256_list.append(record.get("sha256"))

                success_count += 1
                print(f"[OK] {file_path.name}")

            except Exception as e:
                error_count += 1
                print(f"[ERROR] {file_path}: {e}")
                continue

    # -------------------------
    # Save NPY
    # -------------------------
    if save_npy and len(feature_vectors) > 0:
        X = np.vstack(feature_vectors)
        sha256_arr = np.array(sha256_list)

        np.save(npy_path, X)
        np.save(sha_path, sha256_arr)

        print(f"Saved NPY: {npy_path}")
        print(f"Saved SHA: {sha_path}")
        print(f"Shape: {X.shape}")
    elif save_npy:
        print("[WARN] No vectors created.")

    print("\nDONE")
    print(f"Saved JSONL: {json_path}")
    print(f"Total rows processed: {count}")
    print(f"Successful: {success_count}")
    print(f"Errors: {error_count}")


def enrich_with_metadata(record, file_path, metadata_lookup=None):
    if metadata_lookup is None:
        return record

    file_id = file_path.stem

    if file_id not in metadata_lookup:
        print(f"[NO METADATA] {file_path.name}")
        return record

    meta = metadata_lookup[file_id]

    record["label"] = 1 if meta.get("label") == "Blacklist" else 0 
    record["first_submission_date"] = meta.get("first_submission_date")

    if meta.get("md5"):
        record["md5"] = meta["md5"]

    if meta.get("sha1"):
        record["sha1"] = meta["sha1"]

    if meta.get("sha256"):
        record["sha256"] = meta["sha256"]

    if meta.get("family"):
        record["family"] = meta["family"]

    if meta.get("family_confidence") is not None:
        record["family_confidence"] = meta["family_confidence"]

    if meta.get("detection_ratio"):
        record["detection_ratio"] = meta["detection_ratio"]

    if meta.get("file_type"):
        record["file_type"] = meta["file_type"]

    return record

    



def safe_raw_features(extractor, bytez, file_name=None):
    """
    Robust wrapper around raw_features that:
    - catches failures per feature group
    - ensures all keys exist
    - logs missing or broken features
    """

    raw = extractor.raw_features(bytez)

    # Ensure SHA always exists
    if "sha256" not in raw:
        raw["sha256"] = None

    missing_groups = []
    empty_groups = []

    for fe in extractor.features:
        name = fe.name
        data = raw.get(name)

        if data is None:
            print(f"[MISSING] {name} in {file_name}") 

        # Feature missing entirely
        if name not in raw:
            raw[name] = None
            missing_groups.append(name)
            continue

        # Feature exists but empty
        try:
            if raw[name] is None or (
                hasattr(raw[name], "__len__") and len(raw[name]) == 0
            ):
                empty_groups.append(name)
        except Exception:
            pass

    if missing_groups or empty_groups:
        print(f"\n[WARN] {file_name}")
        if missing_groups:
            print("  Missing:", missing_groups)
        if empty_groups:
            print("  Empty:", empty_groups)

    return raw



def safe_vector(extractor, raw):
    """
    Builds feature vector safely with:
    - fallback zeros for missing features
    - guaranteed dimensional consistency
    """

    vectors = []

    for fe in extractor.features:
        name = fe.name

        try:
            if raw.get(name) is None:
                # fallback: zero vector
                v = np.zeros(fe.dim, dtype=np.float32)
            else:
                v = fe.process_raw_features(raw[name])

        except Exception as e:
            print(f"[VECTOR ERROR] {name}: {e}")
            v = np.zeros(fe.dim, dtype=np.float32)

        vectors.append(v)

    return np.hstack(vectors).astype(np.float32)



# =========================
# Utility
# =========================

def is_pe_file(path):
    """Basic check (optional)"""
    return path.is_file()


# =========================
# Main extraction function
# =========================

def extract_from_folder(input_dir, output_dir, save_npy=True, prefix=""):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    extractor = PEFeatureExtractor()

    json_path = output_dir / f"{prefix}_features.jsonl" 

    if save_npy == True: 
        npy_path = output_dir / f"{prefix}_features.npy"
        sha_path = output_dir / f"{prefix}_sha256.npy"


    feature_vectors = []
    sha256_list = [] 
    count = 0 

    with open(json_path, "w") as jf: 

        for file_path in input_dir.rglob("*"):
            if not is_pe_file(file_path):
                continue
            
            print(f"Processing file {count+1}")
            count += 1 
            try:
                with open(file_path, "rb") as f:
                    bytez = f.read()

                # -------------------------
                # RAW FEATURES (JSON)
                # -------------------------
                #raw = extractor.raw_features(bytez)

                raw = safe_raw_features(extractor, bytez, file_path.name) 
                
                if save_npy == True: 
                    vec = safe_vector(extractor, raw) 

                # add filename (useful!)
                raw["file_name"] = file_path.name
                raw["file_path"] = str(file_path)

                #jf.write(json.dumps(raw) + "\n")
                jf.write(json.dumps(raw, indent=None) + "\n") 

                # -------------------------
                # VECTOR FEATURES (NUMPY)
                # -------------------------
                #vec = extractor.process_raw_features(raw)

                if save_npy == True: 
                    feature_vectors.append(vec)
                    sha256_list.append(raw["sha256"])

                print(f"[OK] {file_path.name}")

            except Exception as e:
                print(f"[ERROR] {file_path}: {e}")
                continue

    # -------------------------
    # Save NumPy arrays
    # ------------------------- 
    if save_npy == True:  
        X = np.vstack(feature_vectors)
        sha256_arr = np.array(sha256_list)
        np.save(npy_path, X)
        np.save(sha_path, sha256_arr) 
        print(f"Saved NPY:   {npy_path}")
        print(f"Saved SHA:   {sha_path}")
        print(f"Shape:       {X.shape}")


    print("\n✅ DONE")
    print(f"Saved JSONL: {json_path}")



