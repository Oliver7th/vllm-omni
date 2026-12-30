"""Validate decoded MAGI-2 A/V streams and compare matching frames and PCM against BF16.

Requires Python >=3.10 and FFmpeg >=6 with showinfo, ashowinfo, psnr and ssim.
Example: python metrics.py --bf16 a.mp4 --mxfp8 b.mp4 --mixed c.mp4 --out metrics
Single-file validation: python metrics.py --mixed c.mp4 --out metrics
Each invocation rewrites the summary for the inputs supplied in that invocation.
"""

import argparse
import array
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

MODES = ("bf16", "mxfp8", "mixed")


def executable(value):
    found = shutil.which(value or os.environ.get("FFMPEG") or "ffmpeg")
    if found:
        return str(Path(found).resolve())
    raise SystemExit("Set --ffmpeg or FFMPEG to a working FFmpeg executable.")


def run(ffmpeg, args, out, log):
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-xerror", *args]
    result = subprocess.run(cmd, cwd=out, capture_output=True)
    stderr = result.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    for i, value in enumerate(args):
        if i and args[i - 1] == "-i":
            stderr = stderr.replace(value, "<input>").replace(Path(value).as_posix(), "<input>")
    # Strip input paths from shareable diagnostic logs.
    stderr = re.sub(r"(?m)^(Input #\d+.* from )'.*':$", r"\1'<input>':", stderr)
    (out / log).write_text(stderr, encoding="utf-8")
    if result.returncode:
        raise ValueError(f"FFmpeg exited with {result.returncode}. See {log}.")
    return result.stdout, stderr


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fields(line):
    return dict(re.findall(r"\b(\w+):\s*([^\s]+)", line))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def energy(signal):
    return math.fsum(x * x for x in signal)


def inspect(path, mode, args, out):
    # Keep the showinfo streams separate: FFmpeg may interleave simultaneous log writes.
    _, log = run(
        args.ffmpeg,
        [
            "-copyts",
            "-threads",
            "4",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            "showinfo",
            "-fps_mode",
            "passthrough",
            "-f",
            "null",
            os.devnull,
        ],
        out,
        "video_decode.log",
    )
    pcm_bytes, audio_log = run(
        args.ffmpeg,
        [
            "-copyts",
            "-threads",
            "2",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            "ashowinfo",
            "-c:a",
            "pcm_f32le",
            "-f",
            "f32le",
            "-",
        ],
        out,
        "audio_decode.log",
    )
    pcm = array.array("f")
    pcm.frombytes(pcm_bytes)
    if sys.byteorder != "little":
        pcm.byteswap()
    v = [fields(s) for s in log.splitlines() if "Parsed_showinfo_" in s and " pts_time:" in s]
    a = [fields(s) for s in audio_log.splitlines() if "Parsed_ashowinfo_" in s and " pts_time:" in s]
    if not v or not a or not pcm:
        raise ValueError("No decoded video or audio. See stream decode logs.")
    if any(int(row["n"]) != i for seq in (v, a) for i, row in enumerate(seq)):
        raise ValueError("Missing decoded frame numbers.")
    config = re.search(r"config in time_base:\s*(\d+/\d+),\s*frame_rate:\s*(\d+/\d+)", log)
    if not config:
        raise ValueError("No source frame-rate/time-base metadata.")
    timebase, fps = (float(Fraction(x)) for x in config.groups())
    size, rate, channels = v[0]["s"], int(a[0]["rate"]), int(a[0]["channels"])
    if len({row["s"] for row in v}) != 1 or len({(row["rate"], row["channels"]) for row in a}) != 1:
        raise ValueError("Stream format changed while decoding.")
    times = [int(row["pts"]) * timebase for row in v]
    atimes = [float(row["pts_time"]) for row in a]
    counts = [int(row["nb_samples"]) for row in a]
    aduration = sum(counts) / rate
    vend = times[-1] + (float(v[-1].get("duration_time", 0)) or 1 / fps)
    aend = atimes[-1] + counts[-1] / rate
    start_skew = (atimes[0] - times[0]) * 1000
    end_skew = (aend - vend) * 1000
    video_err = max(abs(t - times[0] - i / fps) for i, t in enumerate(times))
    audio_err = max((abs(t - u - n / rate) for u, t, n in zip(atimes, atimes[1:], counts)), default=0.0)
    tolerance = args.sync_tolerance_ms if args.sync_tolerance_ms is not None else 1000 / args.fps
    en = energy(pcm)
    if not math.isfinite(en) or len(pcm) != channels * sum(counts):
        raise ValueError("Decoded PCM contains invalid values or unexpected sample count.")
    checks = {
        "size": size == args.size,
        "fps": math.isclose(fps, args.fps),
        "frames": len(v) == round(args.seconds * args.fps),
        "video_duration": abs(vend - times[0] - args.seconds) <= max(timebase, 1e-5),
        "audio_duration": abs(aduration - args.seconds) <= tolerance / 1000 + 1e-5,
        "sample_rate": rate == args.sample_rate,
        "channels": channels == args.channels,
        "non_silent": en > 0,
        "video_continuity": video_err <= max(timebase, 1e-5),
        "audio_continuity": audio_err <= max(1 / rate, 1e-4),
        "av_start": abs(start_skew) <= tolerance + 0.01,
        "av_end": abs(end_skew) <= tolerance + 0.01,
    }
    write_csv(
        out / "video_pts.csv",
        [
            dict(frame=i, pts=int(row["pts"]), pts_s=t, checksum=row.get("checksum"))
            for i, (row, t) in enumerate(zip(v, times))
        ],
    )
    write_csv(
        out / "audio_pts.csv",
        [
            dict(packet=i, pts_s=t, samples_per_channel=n, checksum=row.get("checksum"))
            for i, (row, t, n) in enumerate(zip(a, atimes, counts))
        ],
    )
    meta = dict(
        mode=mode,
        file=path.name,
        sha256=digest(path),
        bytes=path.stat().st_size,
        size=size,
        fps=fps,
        frames=len(v),
        pixel_format=v[0]["fmt"],
        video_start_s=times[0],
        video_end_s=vend,
        video_duration_s=vend - times[0],
        audio_start_s=atimes[0],
        audio_end_s=aend,
        audio_duration_s=aduration,
        sample_rate=rate,
        channels=channels,
        samples_per_channel=sum(counts),
        pcm_rms=math.sqrt(en / len(pcm)),
        pcm_peak=max(map(abs, pcm)),
        max_video_pts_error_ms=video_err * 1000,
        max_audio_gap_ms=audio_err * 1000,
        audio_minus_video_start_ms=start_skew,
        audio_minus_video_end_ms=end_skew,
        sync_tolerance_ms=tolerance,
        checks=checks,
        passed=all(checks.values()),
    )
    return meta, pcm, times


def psnr_value(text):
    number = float(text)
    return "inf" if math.isinf(number) else number


def compare(paths, mode, streams, args, out):
    ref, x, rt = streams["bf16"]
    item, y, times = streams[mode]
    if any(ref[k] != item[k] for k in ("size", "fps", "frames", "sample_rate", "channels")):
        raise ValueError("Frame dimensions, frame counts, rates or channel counts differ from BF16.")
    if max(abs(t - u) for t, u in zip(times, rt, strict=True)) > 1e-4:
        raise ValueError("Video presentation timestamps differ from BF16.")
    # Pair by frame index after validating original frame timestamps.
    graph = (
        "[0:v:0]format=yuv420p,settb=1/25,setpts=N,split=2[rp][rs];"
        "[1:v:0]format=yuv420p,settb=1/25,setpts=N,split=2[tp][ts];"
        "[tp][rp]psnr=stats_file=psnr.log:stats_version=2:shortest=1:repeatlast=0[p];"
        "[ts][rs]ssim=stats_file=ssim.log:shortest=1:repeatlast=0[s]"
    )
    _, log = run(
        args.ffmpeg,
        [
            "-threads",
            "4",
            "-i",
            str(paths["bf16"]),
            "-threads",
            "4",
            "-i",
            str(paths[mode]),
            "-filter_complex_threads",
            "4",
            "-filter_complex",
            graph,
            "-map",
            "[p]",
            "-map",
            "[s]",
            "-f",
            "null",
            "-",
        ],
        out,
        "comparison.log",
    )
    rows = []
    scores = [
        [fields(line) for line in (out / f"{metric}.log").read_text().splitlines() if line.startswith("n:")]
        for metric in ("psnr", "ssim")
    ]
    for i, (t, p, s) in enumerate(zip(times, *scores, strict=True)):
        if int(p["n"]) != i + 1 or p["n"] != s["n"]:
            raise ValueError("Mismatched metric frame indices.")
        rows.append(
            dict(
                frame=i,
                pts_s=t,
                psnr_db=psnr_value(p["psnr_avg"]),
                ssim=float(s["All"]),
                psnr_y_db=psnr_value(p["psnr_y"]),
                ssim_y=float(s["Y"]),
            )
        )
    write_csv(out / "vs_bf16_frames.csv", rows)
    video = dict(
        frames=len(rows),
        format="FFmpeg yuv420p, all planes",
        psnr_db=psnr_value(re.search(r"PSNR .*?average:(\S+)", log).group(1)),
        ssim=float(re.search(r"SSIM .*?All:(\S+)", log).group(1)),
        worst_ssim_frame=min(rows, key=lambda row: row["ssim"])["frame"],
        min_ssim=min(row["ssim"] for row in rows),
    )
    rate, channels = item["sample_rate"], item["channels"]
    # Compare overlapping PCM by presentation time with no content-dependent realignment.
    offset = round((item["audio_start_s"] - ref["audio_start_s"]) * rate)
    ix, iy = max(0, offset) * channels, max(0, -offset) * channels
    n = min(len(x) - ix, len(y) - iy)
    if n <= 0:
        raise ValueError("Audio streams do not overlap.")
    x, y = x[ix : ix + n], y[iy : iy + n]
    xx, yy = energy(x), energy(y)
    err = math.fsum((a - b) ** 2 for a, b in zip(x, y))
    audio = dict(
        compared_samples_per_channel=n // channels,
        start_delta_samples=offset,
        bf16_discarded_samples=ref["samples_per_channel"] - n // channels,
        test_discarded_samples=item["samples_per_channel"] - n // channels,
        cosine=math.fsum(a * b for a, b in zip(x, y)) / math.sqrt(xx * yy) if xx and yy else None,
        relative_l2=math.sqrt(err / xx) if xx else None,
        rmse=math.sqrt(err / n),
        max_abs=max(abs(a - b) for a, b in zip(x, y)),
    )
    return dict(reference_sha256=ref["sha256"], video=video, audio=audio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in MODES:
        parser.add_argument("--" + mode, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--seconds", default=10.0, type=float)
    parser.add_argument("--fps", default=25.0, type=float)
    parser.add_argument("--size", default="1280x720")
    parser.add_argument("--channels", default=2, type=int)
    parser.add_argument("--sample-rate", default=44100, type=int)
    parser.add_argument("--sync-tolerance-ms", type=float)
    args = parser.parse_args()
    args.ffmpeg = executable(args.ffmpeg)
    paths = {k: getattr(args, k).resolve() for k in MODES if getattr(args, k)}
    if not paths:
        parser.error("Provide at least one of --bf16, --mxfp8, --mixed")
    version = subprocess.check_output([args.ffmpeg, "-version"], text=True).splitlines()[0]
    streams, results, table = {}, {}, []
    for mode, path in paths.items():
        out = args.out / mode
        out.mkdir(exist_ok=True, parents=True)
        record = {"mode": mode, "passed": False}
        try:
            streams[mode] = inspect(path, mode, args, out)
            record = streams[mode][0]
            if mode != "bf16" and "bf16" in paths:
                if "bf16" not in streams:
                    raise ValueError("BF16 decoding failed. Comparison unavailable.")
                record["vs_bf16"] = compare(paths, mode, streams, args, out)
        except (OSError, ValueError, KeyError, AttributeError, IndexError, ZeroDivisionError) as exc:
            record.update(passed=False, error=str(exc))
        results[mode] = record
        write_json(out / "metrics.json", record)
        diff = record.get("vs_bf16", {})
        summary = {
            k: record.get(k)
            for k in (
                "mode",
                "passed",
                "sha256",
                "size",
                "frames",
                "fps",
                "video_duration_s",
                "audio_duration_s",
                "sample_rate",
                "channels",
                "audio_minus_video_start_ms",
                "audio_minus_video_end_ms",
            )
        }
        summary.update(
            psnr_db=diff.get("video", {}).get("psnr_db"),
            ssim=diff.get("video", {}).get("ssim"),
            audio_cosine=diff.get("audio", {}).get("cosine"),
            audio_rel_l2=diff.get("audio", {}).get("relative_l2"),
            failed_checks=" ".join(k for k, v in record.get("checks", {}).items() if not v),
            error=record.get("error"),
        )
        table.append(summary)
        print(json.dumps(summary, allow_nan=False), flush=True)
    write_csv(args.out / "summary.csv", table)
    write_json(
        args.out / "summary.json",
        dict(
            ffmpeg=version,
            script_sha256=digest(Path(__file__)),
            expected={k: getattr(args, k) for k in ("size", "seconds", "fps", "channels", "sample_rate")},
            scope="Checks decode and timestamp continuity. Semantic synchronization and generation quality require human review.",
            modes=results,
        ),
    )
    return 0 if all(r["passed"] for r in results.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
