import argparse
from pathlib import Path

import numpy as np
from scipy import signal

from . import NATIVE_RATES
from ._io import read, write
from .features import MAIN, read_header


def ncc(search,template):
    search=search-search.mean()
    template=template-template.mean();n=len(template)
    numer=signal.correlate(search,template,mode='valid',method='fft')
    ss=np.r_[0,np.cumsum(search)];sq=np.r_[0,np.cumsum(search*search)]
    var=np.maximum((sq[n:]-sq[:-n])-(ss[n:]-ss[:-n])**2/n,1e-20)
    return numer/np.sqrt(var*np.sum(template**2))


def open_wave(path):
    names, scale, fs, binary, _, _ = read_header(path)
    if fs not in NATIVE_RATES or len(set(names)) != len(names) or not set(MAIN).issubset(names):
        raise ValueError(f'Unsupported sample rate or channel layout in {path.name}')
    wave = np.memmap(binary, dtype='<f4', mode='r').reshape(-1, len(names))
    return names, scale, int(fs), wave


def locate(header, cut, *, subject, task, ses, part, approx_start_s, channel_offset, wide_search):
    names, scale, fs, wave = open_wave(cut)
    duration = len(wave) / fs
    if duration < 20:
        raise ValueError(f"{task}: segment is too short for five model windows.")
    channels, units, rate, raw = open_wave(header)
    sos = signal.butter(3, [2, 40], fs=rate, btype='bandpass', output='sos')
    estimates, correlations = [], []
    for fraction in (.25, .5, .75):
        first = int(round(duration * fraction * fs)) - 2 * fs
        offset = first / fs
        guess = approx_start_s + offset
        lo, hi = max(0, round((guess - 20) * rate)), min(len(raw), round((guess + 24) * rate))
        if wide_search:
            lo, hi = 0, len(raw)
        if hi - lo < 4 * rate:
            raise ValueError(f'{task}: not enough source samples around boundary')
        votes = []
        for channel in ('FZ', 'CZ', 'OZ'):
            c = names.index(channel)
            r = (channels.index(channel) + channel_offset) % len(channels)
            template = np.asarray(wave[first:first + 4 * fs, c], dtype=np.float64) * scale[c]
            if fs != rate:
                template = signal.resample_poly(template, rate, fs)
            target = np.asarray(raw[lo:hi, r], dtype=np.float64) * units[r]
            trim = rate // 2
            template = signal.sosfiltfilt(sos, template)[trim:-trim]
            target = signal.sosfiltfilt(sos, target)
            if not (np.isfinite(template).all() and np.isfinite(target).all()) or template.std() == 0:
                raise ValueError(f'{task}: invalid waveform for matching')
            votes.append(ncc(target, template))
        score = np.mean(votes, axis=0)
        peak = int(score.argmax())
        correlations.append(float(score[peak]))
        estimates.append((lo + peak - trim) / rate - offset)
    first = round(np.median(estimates) * rate)
    last = first + round(duration * rate)
    if min(correlations) < .90 or np.ptp(estimates) > .020 or not 0 <= first < last <= len(raw):
        raise ValueError(f'{task}: three-point boundary verification failed')
    mapping = dict(subject=subject, task=task, session=ses, source_part=part, source_header=str(header),
                   source_first=first, source_stop=last, original_cut_header=str(cut),
                   original_cut_duration=duration, source_channel_offset=channel_offset,
                   min_correlation=min(correlations), match_spread_s=float(np.ptp(estimates)))
    return mapping


def main():
    parser = argparse.ArgumentParser(description="Align VEED trial clips to a continuous BrainVision acquisition block.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output directory for one block")
    args = parser.parse_args()
    spec = read(args.manifest)
    root = args.manifest.resolve().parent
    header = root / spec["source_header"]
    _, _, rate, raw = open_wave(header)
    subject, part = spec["subject"], spec["part"]
    mappings = [
        locate(
            header, root / trial["cut_header"],
            subject=subject, task=trial["task"], ses=trial["session"], part=part,
            approx_start_s=trial["approx_start_s"],
            channel_offset=spec.get("channel_offset", 0),
            wide_search=spec.get("wide_search", False),
        )
        for trial in spec["trials"]
    ]
    if not mappings:
        raise ValueError("Include at least one trial for this block.")
    write(args.output / "job.json", dict(
        subject=subject, part=part, source_header=str(header), fs=rate, samples=len(raw),
        global_start=0, global_stop=len(raw) / rate,
    ))
    write(args.output / "mapping.json", mappings)


if __name__ == "__main__":
    main()
