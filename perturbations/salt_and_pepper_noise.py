from pathlib import Path
import random
import hashlib
import csv

 

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def add_salt_pepper_noise(data: bytes, p: float, rng: random.Random) -> tuple[bytes, int, int]:
    """
    Salt-and-pepper byte perturbation.

    Randomly selects p% of byte positions.
    Each selected byte is replaced with either 0x00 or 0xFF.

    Returns:
      noisy_data, bytes_selected, bytes_changed
    """
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")

    arr = bytearray(data)
    n = len(arr)

    if n == 0:
        return bytes(arr), 0, 0

    k = int(n * p)

    if k == 0 and p > 0:
        k = 1

    positions = rng.sample(range(n), k)

    changed = 0
    for i in positions:
        old = arr[i]
        new = 0x00 if rng.random() < 0.5 else 0xFF
        arr[i] = new

        if new != old:
            changed += 1

    return bytes(arr), k, changed


def perturb_dataset_multiple_budgets(
    input_dir: str,
    output_dir: str,
    num_files: int = 10_000,
    budgets: tuple[float, ...] = (0.0001, 0.001, 0.01),
    seed: int = 1234,
    recursive: bool = True,
):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    selector_rng = random.Random(seed)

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
                "noise_rate",
                "original_path",
                "output_path",
                "file_size",
                "original_sha256",
                "perturbed_sha256",
                "seed",
                "bytes_selected",
                "bytes_changed",
            ],
        )
        writer.writeheader()

        for idx, src in enumerate(selected_files, start=1):
            rel = src.relative_to(input_path)
            data = src.read_bytes()
            original_hash = sha256_bytes(data)

            for budget_id, p in enumerate(budgets, start=1):
                budget_name = f"p_{p:g}".replace(".", "_")

                # Different deterministic RNG stream per file and budget
                perturb_seed = seed + idx * 1000 + budget_id
                perturb_rng = random.Random(perturb_seed)

                noisy_data, bytes_selected, bytes_changed = add_salt_pepper_noise(
                    data=data,
                    p=p,
                    rng=perturb_rng,
                )

                dst = output_path / budget_name / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(noisy_data)

                writer.writerow(
                    {
                        "index": idx,
                        "budget_name": budget_name,
                        "noise_rate": p,
                        "original_path": str(src),
                        "output_path": str(dst),
                        "file_size": len(data),
                        "original_sha256": original_hash,
                        "perturbed_sha256": sha256_bytes(noisy_data),
                        "seed": perturb_seed,
                        "bytes_selected": bytes_selected,
                        "bytes_changed": bytes_changed,
                    }
                )

            if idx % 500 == 0:
                print(f"Processed {idx}/{num_files}")

    print(f"Done. Metadata saved to: {metadata_path}")



if __name__ == "__main__":
    perturb_dataset_multiple_budgets(
        input_dir="/media/mzainab/Extreme SSD1/VirusShare_00499_and_conatix/unpacked_exe/",
        output_dir="/media/mzainab/Extreme SSD1/constraint_learning_dataset/validity_set/perturbed_files/salt_and_pepper_noise",
        num_files=10_000,
        budgets=(0.0001, 0.001, 0.01),
        seed=1234,
        recursive=True,
    )