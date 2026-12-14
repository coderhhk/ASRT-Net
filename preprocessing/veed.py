import argparse
from pathlib import Path

import numpy as np

from . import VEED_HZ
from .features import MAIN, differential_entropy, fit, lds, read_header, transform

TASKS = (("happiness", "12"), ("sadness", "06"))
FRAME_SAMPLES = 2 * VEED_HZ
FRAME_HOP = VEED_HZ // 2
WINDOW_SAMPLES = 12 * VEED_HZ
WINDOW_HOP = 2 * VEED_HZ
FRAMES_PER_WINDOW = 1 + (WINDOW_SAMPLES - FRAME_SAMPLES) // FRAME_HOP


def open_trial(header):
    names, scales, rate, binary, _, _ = read_header(header)
    if rate != VEED_HZ or names != MAIN:
        raise ValueError(f"Expected a cleaned {VEED_HZ} Hz BrainVision file in ASRT-Net channel order.")
    samples = np.memmap(binary, dtype="<f4", mode="r").reshape(-1, len(MAIN))
    with np.load(header.with_name(header.stem + "_validity.npz"), allow_pickle=False) as packet:
        if "fs_hz" in packet and packet["fs_hz"].item() != VEED_HZ:
            raise ValueError("Validity mask and BrainVision sampling rates must match.")
        valid = np.asarray(packet["valid_samples"], dtype=bool)
    if valid.ndim != 1 or len(valid) != len(samples):
        raise ValueError("Validity mask length must match the BrainVision recording.")
    return samples, scales, valid


def trial_features(samples, scales, valid):
    prefix = np.r_[0, np.cumsum(~valid, dtype=np.int64)]
    frame_starts = np.arange(0, len(samples) - FRAME_SAMPLES + 1, FRAME_HOP)
    indices = np.flatnonzero(prefix[frame_starts + FRAME_SAMPLES] == prefix[frame_starts])
    starts = np.arange(0, len(samples) - WINDOW_SAMPLES + 1, WINDOW_HOP)
    starts = starts[prefix[starts + WINDOW_SAMPLES] == prefix[starts]]
    if len(starts) < 5:
        raise ValueError(f"VEED trial has {len(starts)} valid windows; at least 5 are required.")

    frames = np.full((len(frame_starts), 62, 5), np.nan, dtype=np.float32)
    for begin in range(0, len(indices), 64):
        group = indices[begin:begin+64]
        batch = np.stack([
            np.asarray(samples[t:t + FRAME_SAMPLES], dtype=np.float64).T * scales[:, None]
            for t in frame_starts[group]
        ])
        frames[group] = differential_entropy(batch, VEED_HZ)

    for group in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        frames[group] = lds(frames[group]).astype(np.float32)
    frame_ids = starts[:, None] // FRAME_HOP + np.arange(FRAMES_PER_WINDOW)
    return frames[frame_ids], frames[indices], starts


def prepare_subject(cleaned, subject, output):
    windows, retained, starts, labels, segments = [], [], [], [], []
    for label, (task, session) in enumerate(TASKS):
        candidates = sorted((cleaned / subject / f"ses-{session}/eeg").glob("*.vhdr"))
        if len(candidates) != 1:
            raise ValueError(f"{subject} {task}: expected one cleaned BrainVision file.")
        x, valid_frames, start = trial_features(*open_trial(candidates[0]))
        windows.append(x)
        retained.append(valid_frames)
        starts.append(start)
        labels.append(np.full(len(x), label, dtype=np.int64))
        segments.append(np.full(len(x), task))
    mean, std = fit(np.concatenate(retained))
    x = transform(np.concatenate(windows), mean, std)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / f"{subject}.npz", x=x, y=np.concatenate(labels), subject=np.full(len(x), subject),
        segment=np.concatenate(segments), start=np.concatenate(starts), fs_hz=VEED_HZ,
        norm_mean=mean, norm_std=std,
    )
    return len(x)


def main():
    parser = argparse.ArgumentParser(description="Extract VEED DE-LDS windows from cleaned BrainVision files with validity masks.")
    parser.add_argument("--source", type=Path, required=True, help="Cleaned VEED participant directory")
    parser.add_argument("--output", type=Path, required=True, help="Feature directory")
    parser.add_argument("--subjects", nargs="+", required=True, help="Participant directory names")
    args = parser.parse_args()
    for subject in args.subjects:
        if Path(subject).name != subject or subject in (".", ".."):
            parser.error("--subjects requires directory names, not paths")
        print(f"{subject}: {prepare_subject(args.source, subject, args.output)} windows")


if __name__ == "__main__":
    main()
