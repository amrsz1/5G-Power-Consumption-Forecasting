import os
import joblib
import torch

MODELS_DIR = "models"


def format_mb(size_bytes: int) -> str:
    return f"{size_bytes / (1024 * 1024):.3f} MB"


def main():
    if not os.path.isdir(MODELS_DIR):
        print(f"[ERROR] '{MODELS_DIR}' directory not found.")
        return

    print("=" * 78)
    print("TASK 12.1: MODEL ARTIFACT COMPRESSION & GITHUB SIZE AUDIT")
    print("=" * 78)

    total_before = 0
    total_after = 0

    for root, _, files in os.walk(MODELS_DIR):
        for fname in sorted(files):
            fpath = os.path.join(root, fname)
            orig_size = os.path.getsize(fpath)
            total_before += orig_size

            if fname.endswith((".joblib", ".pkl")):
                obj = joblib.load(fpath)
                joblib.dump(obj, fpath, compress=("zlib", 3))
                new_size = os.path.getsize(fpath)
                total_after += new_size
                ratio = (1.0 - (new_size / max(orig_size, 1))) * 100.0
                print(f"[JOBLIB] {fname:<42} {format_mb(orig_size)} -> {format_mb(new_size)} ({ratio:+.1f}%)")

            elif fname.endswith(".pt"):
                # Re-save state_dict cleanly with standard zip serialization
                ckpt = torch.load(fpath, map_location="cpu", weights_only=False)
                torch.save(ckpt, fpath)
                new_size = os.path.getsize(fpath)
                total_after += new_size
                flag = "OK (<25MB)" if new_size < 25 * 1024 * 1024 else "WARNING (>25MB)"
                print(f"[TORCH ] {fname:<42} {format_mb(orig_size)} -> {format_mb(new_size)} [{flag}]")

            else:
                total_after += orig_size
                print(f"[OTHER ] {fname:<42} {format_mb(orig_size)}")

    print("-" * 78)
    print(f"TOTAL MODELS FOOTPRINT: {format_mb(total_before)} -> {format_mb(total_after)}")
    print("=" * 78)


if __name__ == "__main__":
    main()