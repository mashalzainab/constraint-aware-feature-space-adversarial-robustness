from pathlib import Path
import random
import hashlib
import csv

 

 

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

 

 

def generate_unrealizable_noise_bytes(
    data: bytes,
    corruption_ratio: float,
    rng: random.Random,
) -> tuple[bytes, int, int]:
    """
    Randomly overwrite selected bytes with values from 0..255.

 

    corruption_ratio=0.05 means overwrite 5% of bytes.

 

    Returns:
      noisy_data, bytes_selected, bytes_changed
    """
    if not (0 <= corruption_ratio <= 1):
        raise ValueError("corruption_ratio must be between 0 and 1")

 

    arr = bytearray(data)

 

    if len(arr) == 0:
        return bytes(arr), 0, 0

 

    num_flips = int(len(arr) * corruption_ratio)

 

    if num_flips == 0 and corruption_ratio > 0:
        num_flips = 1

 

    indices = rng.sample(range(len(arr)), num_flips)

 

    changed = 0
    for idx in indices:
        old = arr[idx]
        new = rng.randint(0, 255)
        arr[idx] = new

 

        if new != old:
            changed += 1

 

    return bytes(arr), num_flips, changed

 

 

def generate_unrealizable_dataset_same_selection(
    input_dir: str,
    output_dir: str,
    num_files: int = 10_000,
    corruption_budgets: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.05),
    selection_seed: int = 1234,
    noise_seed: int = 42,
    recursive: bool = True,
):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

 

    selector_rng = random.Random(selection_seed)

 

    if recursive:
        files = sorted([p for p in input_path.rglob("*") if p.is_file()])
    else:
        files = sorted([p for p in input_path.iterdir() if p.is_file()])

 

    if len(files) < num_files:
        raise ValueError(f"Only found {len(files)} files, but requested {num_files}")

 

    selected_files = selector_rng.sample(files, num_files)

 

    metadata_path = output_path / "metadata.csv"

 

    with metadata_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=[
                "index",
                "budget_name",
                "corruption_ratio",
                "original_path",
                "output_path",
                "file_size",
                "original_sha256",
                "perturbed_sha256",
                "selection_seed",
                "noise_seed",
                "bytes_selected",
                "bytes_changed",
            ],
        )
        writer.writeheader()

 

        for idx, src in enumerate(selected_files, start=1):
            rel = src.relative_to(input_path)
            data = src.read_bytes()
            original_hash = sha256_bytes(data)

 

            for budget_id, ratio in enumerate(corruption_budgets, start=1):
                budget_name = f"ratio_{ratio:g}".replace(".", "_")

 

                # Deterministic but different random stream per file and budget
                per_file_seed = noise_seed + idx * 1000 + budget_id
                rng = random.Random(per_file_seed)

 

                noisy_data, bytes_selected, bytes_changed = generate_unrealizable_noise_bytes(
                    data=data,
                    corruption_ratio=ratio,
                    rng=rng,
                )

 

                dst = output_path / budget_name / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(noisy_data)

 

                writer.writerow(
                    {
                        "index": idx,
                        "budget_name": budget_name,
                        "corruption_ratio": ratio,
                        "original_path": str(src),
                        "output_path": str(dst),
                        "file_size": len(data),
                        "original_sha256": original_hash,
                        "perturbed_sha256": sha256_bytes(noisy_data),
                        "selection_seed": selection_seed,
                        "noise_seed": per_file_seed,
                        "bytes_selected": bytes_selected,
                        "bytes_changed": bytes_changed,
                    }
                )

 

            if idx % 500 == 0:
                print(f"Processed {idx}/{num_files}")

 

    print(f"Done. Metadata saved to: {metadata_path}")

 

 

if __name__ == "__main__":
    generate_unrealizable_dataset_same_selection(
        input_dir="/media/mzainab/Extreme SSD1/VirusShare_00499_and_conatix/unpacked_exe/",
        output_dir="/media/mzainab/Extreme SSD1/constraint_learning_dataset/validity_set/perturbed_files/random_binary_noise",
        num_files=10_000,
        corruption_budgets=(0.0001, 0.001, 0.01),
        selection_seed=1234,   # must match your salt-and-pepper script
        noise_seed=42,
        recursive=True,
    ) 