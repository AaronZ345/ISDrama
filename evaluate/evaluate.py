import numpy as np
import tqdm
import argparse
import warnings
from pathlib import Path

# Read IPD and ILD from .npy files

def read_IPD_ILD_from_npy(npy_path):
    """
    Read IPD and ILD matrices from a .npy file.

    Args:
        npy_path (str): Path to a numeric .npy array with shape (2, time, mel).

    Returns:
        (IPD_mel, ILD_mel): Tuple containing two 2D numpy arrays.
    """
    data = np.load(npy_path, allow_pickle=False)
    if data.ndim != 3 or data.shape[0] != 2:
        raise ValueError(f"Expected numeric IPD/ILD features with shape (2, time, mel): {npy_path}")
    return data[0], data[1]


def _feature_matrix(matrix, name):
    a = np.asarray(matrix)
    if a.ndim != 2 or not a.size or a.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a nonempty two-dimensional numeric array")
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must contain only finite values")
    return a


def calculate_mae(matrix_a, matrix_b, *, allow_truncation=False, phase=False):
    a = _feature_matrix(matrix_a, "MAE reference")
    b = _feature_matrix(matrix_b, "MAE prediction")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"MAE feature dimensions differ: {a.shape} and {b.shape}")

    min_rows = min(a.shape[0], b.shape[0])
    if a.shape[0] != b.shape[0]:
        if not allow_truncation:
            raise ValueError(f"MAE frame counts differ: {a.shape[0]} and {b.shape[0]}")
        warnings.warn(
            f"MAE uses {min_rows} aligned frames out of {a.shape[0]} reference "
            f"and {b.shape[0]} prediction frames",
            RuntimeWarning,
            stacklevel=2,
        )

    delta = a[:min_rows] - b[:min_rows]
    if phase:
        delta = np.arctan2(np.sin(delta), np.cos(delta))
    mae = np.mean(np.abs(delta))
    if not np.isfinite(mae):
        raise ValueError("MAE is not finite")
    return float(mae)


def calculate_mae_time(matrix_a, matrix_b, normalization="mean", *, allow_truncation=False, phase=False):
    """Compute elementwise MAE; legacy reproduces the old extra frame division."""
    if normalization not in ("mean", "legacy"):
        raise ValueError(f"Unknown MAE normalization: {normalization}")
    mae_value = calculate_mae(
        matrix_a, matrix_b, allow_truncation=allow_truncation or normalization == "legacy", phase=phase
    )
    if normalization == "legacy":
        return mae_value / min(np.asarray(matrix_a).shape[0], np.asarray(matrix_b).shape[0])
    return mae_value


def segment_cosines(matrix_a, matrix_b, epsilon=1e-8, *, phase=False):
    a = _feature_matrix(matrix_a, "Cosine reference")
    b = _feature_matrix(matrix_b, "Cosine prediction")
    if a.shape != b.shape:
        raise ValueError(f"Cosine feature shapes differ: {a.shape} and {b.shape}")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Cosine epsilon must be finite and nonnegative")
    if a.shape[1] == 1:
        a, b = a.T, b.T
    if phase:
        return np.mean(np.cos(np.remainder(a, 2 * np.pi) - np.remainder(b, 2 * np.pi)), axis=1)

    def unit_vector(values):
        scale = np.max(np.abs(values), axis=1, keepdims=True)
        if np.any(scale == 0):
            raise ValueError("Cosine similarity is undefined for a zero-norm vector")
        values = values / scale
        norm = np.linalg.norm(values, axis=1, keepdims=True)
        if np.any(norm <= epsilon):
            raise ValueError("Cosine similarity is undefined for a zero-norm vector")
        return values / norm

    return np.clip(np.sum(unit_vector(a) * unit_vector(b), axis=1), -1.0, 1.0)


def matrix_cosine_similarity(matrix_a, matrix_b, epsilon=1e-8, *, phase=False):
    return float(segment_cosines(matrix_a, matrix_b, epsilon, phase=phase).mean())


def frequency_band_similarity(matrix_a, matrix_b, sr=16000, n_fft=512):
    """
    Compute weighted cosine similarity across coarse frequency bands.

    Args:
        matrix_a : ndarray
        matrix_b : ndarray
        sr : int - Sample rate assumed for frequency axis construction
        n_fft : int - FFT size (used to reconstruct frequency bins)

    Returns:
        float - Weighted average similarity.
    """
    a = _feature_matrix(matrix_a, "Frequency-band reference")
    b = _feature_matrix(matrix_b, "Frequency-band prediction")
    if a.shape != b.shape:
        raise ValueError(f"Frequency-band feature shapes differ: {a.shape} and {b.shape}")
    if sr <= 0 or n_fft <= 0 or a.shape[1] != n_fft // 2 + 1:
        raise ValueError("Frequency-band similarity requires matching FFT bins")

    # Frequency band definitions (approximate auditory bands)
    freq_bands = [
        (0, 500),      # Low
        (500, 2000),   # Mid
        (2000, 20000)  # High
    ]

    freqs = np.fft.rfftfreq(n_fft, d=1 / sr)
    bin_indices = [np.where((freqs >= low) & (freqs < high))[0] for low, high in freq_bands]

    # Band weights (emphasize mid/high frequencies)
    weights = [0.2, 0.5, 0.3]
    total_score = 0
    total_weight = 0
    for idx, w in zip(bin_indices, weights):
        if not idx.size:
            continue
        a_band = a[:, idx]
        b_band = b[:, idx]

        a_silent = not np.any(a_band)
        b_silent = not np.any(b_band)
        if a_silent and b_silent:
            continue

        score = 0.0 if a_silent or b_silent else matrix_cosine_similarity(
            a_band.reshape(1, -1), b_band.reshape(1, -1)
        )
        total_score += w * score
        total_weight += w

    if not total_weight:
        raise ValueError("Frequency-band similarity is undefined for two silent inputs")
    return total_score / total_weight


def paired_files(gt_dir, pred_dir, suffix):
    gt_files = {path.name: path for path in Path(gt_dir).glob(f"*{suffix}")}
    pred_files = {path.name: path for path in Path(pred_dir).glob(f"*{suffix}")}
    if not gt_files or gt_files.keys() != pred_files.keys():
        missing = sorted(gt_files.keys() - pred_files.keys())
        extra = sorted(pred_files.keys() - gt_files.keys())
        raise ValueError(
            f"Expected nonempty matching {suffix} files; missing predictions: {missing}; "
            f"extra predictions: {extra}"
        )
    return [(gt_files[name], pred_files[name]) for name in sorted(gt_files)]


def main():
    parser = argparse.ArgumentParser(description="Evaluate paired spatial audio features.")
    parser.add_argument("--gt-dir", default="./outputs/gt/npy")
    parser.add_argument("--pred-dir", default="./outputs/infer/npy")
    parser.add_argument("--mae-normalization", choices=("mean", "legacy"), default="mean")
    parser.add_argument("--allow-truncation", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true", help="Evaluate IPD/ILD only.")
    args = parser.parse_args()
    feature_pairs = paired_files(args.gt_dir, args.pred_dir, "_feature.npy")
    dis_pairs = [] if args.skip_embeddings else paired_files(args.gt_dir, args.pred_dir, "_dis.npy")
    azi_pairs = [] if args.skip_embeddings else paired_files(args.gt_dir, args.pred_dir, "_azi.npy")
    if not args.skip_embeddings:
        names = {gt.name[:-len("_feature.npy")] for gt, _ in feature_pairs}
        if {p.name[:-len("_dis.npy")] for p, _ in dis_pairs} != {p.name[:-len("_azi.npy")] for p, _ in azi_pairs}:
            raise ValueError("Distance and azimuth segments differ")
        for pairs, suffix in ((dis_pairs, "_dis.npy"), (azi_pairs, "_azi.npy")):
            stems = {gt.name[:-len(suffix)] for gt, _ in pairs}
            if stems == names:
                continue
            segments = {}
            for stem in stems:
                number, sep, name = stem.partition(".")
                if not sep or not number.isdigit() or len(number) != 8:
                    raise ValueError(f"Invalid segment: {stem}")
                segments.setdefault(name, []).append(int(number))
            if segments.keys() != names or any(sorted(v) != list(range(len(v))) for v in segments.values()):
                raise ValueError(f"{suffix} embeddings must cover the same audio items as IPD/ILD features")

    IPD_MAE_LIST = []
    ILD_MAE_LIST = []

    # Compute IPD and ILD MAE
    for gt_npy_file, pred_npy_file in tqdm.tqdm(feature_pairs, desc='evaluate IPD and ILD'):
        gt_IPD, gt_ILD = read_IPD_ILD_from_npy(gt_npy_file)
        pred_IPD, pred_ILD = read_IPD_ILD_from_npy(pred_npy_file)
        IPD_mae = calculate_mae_time(
            gt_IPD, pred_IPD, args.mae_normalization, allow_truncation=args.allow_truncation, phase=True
        )
        ILD_mae = calculate_mae_time(
            gt_ILD, pred_ILD, args.mae_normalization, allow_truncation=args.allow_truncation
        )
        IPD_MAE_LIST.append(IPD_mae)
        ILD_MAE_LIST.append(ILD_mae)

    ipd_mae_loss = round(sum(IPD_MAE_LIST) / len(IPD_MAE_LIST) * 100, 4)
    ild_mae_loss = round(sum(ILD_MAE_LIST) / len(ILD_MAE_LIST) * 100, 4)

    print(f'MAE normalization: {args.mae_normalization}')
    print(f'IPD mae(x100): {ipd_mae_loss}')
    print(f'ILD mae(x100): {ild_mae_loss}')
    if args.skip_embeddings:
        return

    # Compute distance and azimuth cosine similarity
    dis_scores = []
    azi_scores = []

    for gt_dis_npy_file, pred_dis_npy_file in tqdm.tqdm(dis_pairs, desc='evaluate distance cos'):
        gt_dis_tokens = np.load(gt_dis_npy_file, allow_pickle=False)
        pred_dis_tokens = np.load(pred_dis_npy_file, allow_pickle=False)
        dis_scores.extend(segment_cosines(gt_dis_tokens, pred_dis_tokens))

    for gt_azi_npy_file, pred_azi_npy_file in tqdm.tqdm(azi_pairs, desc='evaluate azimuth cos'):
        gt_azi_tokens = np.load(gt_azi_npy_file, allow_pickle=False)
        pred_azi_tokens = np.load(pred_azi_npy_file, allow_pickle=False)
        azi_scores.extend(segment_cosines(gt_azi_tokens, pred_azi_tokens))

    dis_cos = np.mean(dis_scores) if dis_scores else float('nan')
    azi_cos = np.mean(azi_scores) if azi_scores else float('nan')

    print(f"dis Cosine Similarity: {dis_cos:.4f} (-1~1 scale)")
    print(f"azi Cosine Similarity: {azi_cos:.4f} (-1~1 scale)")


if __name__ == "__main__":
    main()
