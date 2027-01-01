"""Extract and evaluate paired spatial audio features from the repository root."""

import argparse
from pathlib import Path
import subprocess
import shutil
import sys


def audio_items(directory):
    items = {p.stem: p for p in directory.glob("*.wav") if p.is_file()}
    return items or {p.parent.name: p for p in directory.glob("*/binaural.wav") if p.is_file()}


def check_segments(directory, items):
    import soundfile as sf

    expected = set()
    for name, path in items.items():
        info = sf.info(path)
        count = (info.frames + info.samplerate - 1) // info.samplerate
        expected.update(f"{i:08d}.{name}" for i in range(count))
    for suffix in ("_azi.npy", "_dis.npy"):
        if {p.name[:-len(suffix)] for p in directory.glob(f"*{suffix}")} != expected:
            raise ValueError(f"Incomplete {suffix} segments")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", type=Path, default=root / "data/gt")
    parser.add_argument("--pred-dir", type=Path, default=root / "data/infer")
    parser.add_argument("--checkpoint", type=Path, default=root / "ckpt/finetuned.pth")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-embeddings", action="store_true", help="Extract and evaluate IPD/ILD only.")
    parser.add_argument("--mae-normalization", choices=("mean", "legacy"), default="mean")
    parser.add_argument("--allow-truncation", action="store_true")
    args = parser.parse_args()
    gt_dir, pred_dir = args.gt_dir.resolve(), args.pred_dir.resolve()
    inputs = {"gt": audio_items(gt_dir), "infer": audio_items(pred_dir)}
    if not inputs["gt"] or inputs["gt"].keys() != inputs["infer"].keys():
        parser.error("Ground-truth and prediction directories must contain the same nonempty set of WAV filenames.")
    if not args.skip_embeddings and not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")

    output_root = args.output_dir.resolve()
    try:
        output_root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output directory already exists: {output_root}. Choose a fresh --output-dir.")
    outputs = {kind: output_root / kind / "npy" for kind in ("gt", "infer")}
    try:
        for kind, audio_dir in (("gt", gt_dir), ("infer", pred_dir)):
            output_dir = outputs[kind]
            output_dir.mkdir(parents=True, exist_ok=True)
            if not args.skip_embeddings:
                subprocess.run([
                    sys.executable, str(root / "main.py"),
                    "--model", "build_EVA", "--dataset", "mrsaudio",
                    "--audio_path_root", str(audio_dir),
                    "--output_dir", str(output_dir),
                    "--finetune", str(args.checkpoint.resolve()),
                    "--device", args.device, "--nb_classes", "355",
                    "--batch_size", "32", "--num_workers", "4",
                    "--audio_normalize", "--eval",
                ], cwd=root, check=True)
                check_segments(output_dir, inputs[kind])
            subprocess.run([
                sys.executable, str(root / "evaluate/gen_ipd_ild.py"),
                "--audio-dir", str(audio_dir), "--output-dir", str(output_dir),
            ], cwd=root, check=True)

        command = [
            sys.executable, str(root / "evaluate/evaluate.py"),
            "--gt-dir", str(outputs["gt"]), "--pred-dir", str(outputs["infer"]),
            "--mae-normalization", args.mae_normalization,
        ]
        if args.skip_embeddings:
            command.append("--skip-embeddings")
        if args.allow_truncation:
            command.append("--allow-truncation")
        subprocess.run(command, cwd=root, check=True)
    except BaseException:
        shutil.rmtree(output_root)
        raise


if __name__ == "__main__":
    main()
