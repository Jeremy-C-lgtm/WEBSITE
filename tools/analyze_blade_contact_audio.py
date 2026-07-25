"""Find candidate blade-contact transients in video audio and plot waveforms."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks, stft


def decode_audio(path: Path, sample_rate: int) -> np.ndarray:
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    return np.frombuffer(result.stdout, dtype=np.float32)


def robust_z(values: np.ndarray) -> np.ndarray:
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    return (values - median) / max(1.4826 * mad, 1e-8)


def analyze(audio: np.ndarray, sample_rate: int):
    nperseg = int(0.025 * sample_rate)
    hop = int(0.010 * sample_rate)
    _, times, spectrum = stft(
        audio,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg - hop,
        boundary=None,
        padded=False,
    )
    magnitude = np.abs(spectrum)
    rms = np.sqrt(np.mean(magnitude**2, axis=0) + 1e-12)
    log_rms = np.log1p(1000 * rms)
    energy_onset = np.maximum(0, np.diff(log_rms, prepend=log_rms[0]))

    frequencies = np.fft.rfftfreq(nperseg, 1 / sample_rate)
    high = magnitude[frequencies >= 2500]
    high_flux = np.maximum(0, np.diff(high, axis=1, prepend=high[:, :1])).sum(axis=0)

    score = np.maximum(robust_z(energy_onset), 0) + np.maximum(robust_z(high_flux), 0)
    distance = max(1, round(0.12 / (hop / sample_rate)))
    peaks, properties = find_peaks(score, height=3.0, distance=distance, prominence=1.5)
    ranked = sorted(peaks, key=lambda index: score[index], reverse=True)[:5]
    candidates = [
        {
            "time_seconds": round(float(times[index]), 3),
            "transient_score": round(float(score[index]), 2),
            "relative_energy": round(float(robust_z(log_rms)[index]), 2),
        }
        for index in ranked
    ]
    return times, log_rms, score, candidates


def plot_clip(
    clip_name: str,
    audio: np.ndarray,
    sample_rate: int,
    times: np.ndarray,
    envelope: np.ndarray,
    score: np.ndarray,
    candidates: list[dict],
    output: Path,
):
    waveform_times = np.arange(len(audio)) / sample_rate
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(waveform_times, audio, color="#415a77", linewidth=0.5)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title(f"{clip_name}: audio waveform")
    axes[1].plot(times, score, color="#18705a", linewidth=1.0, label="Transient score")
    axes[1].plot(times, envelope, color="#d18b20", linewidth=0.8, alpha=0.7, label="Log energy")
    for candidate in candidates:
        time = candidate["time_seconds"]
        axes[0].axvline(time, color="#c23b3b", alpha=0.55, linewidth=1)
        axes[1].axvline(time, color="#c23b3b", alpha=0.55, linewidth=1)
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Score")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for video in sorted(source.glob("*.mp4")):
        audio = decode_audio(video, args.sample_rate)
        if not len(audio):
            results.append({"clip": video.stem, "audio": False, "candidates": []})
            continue
        times, envelope, score, candidates = analyze(audio, args.sample_rate)
        plot_clip(
            video.stem,
            audio,
            args.sample_rate,
            times,
            envelope,
            score,
            candidates,
            output / f"{video.stem}_waveform.png",
        )
        results.append(
            {
                "clip": video.stem,
                "audio": True,
                "duration_seconds": round(len(audio) / args.sample_rate, 3),
                "candidates": candidates,
            }
        )
        print(f"{video.stem}: {candidates}")

    (output / "blade_contact_candidates.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
