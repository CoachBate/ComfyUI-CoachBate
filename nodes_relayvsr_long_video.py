"""Bounded, disk-backed RelayVSR long-video processing inside Pixaroma's loop.

Three nodes: Plan (probe + sizing + job manifest), Chunk (decode one bounded
chunk -> optional RTX frame doubling -> optional DLSS5 -> one-step RelayVSR ->
optional RTX HDR -> NVENC to a temp MP4), Assemble (stream-copy the chunks into
one MP4 and restore the source audio). No IMAGE batch ever crosses a loop
socket; only the job-manifest path does. See docs/relayvsr-long-video.md.

Originally written by Codex as the standalone ComfyUI-RelayVSR-LongVideo pack
(2026-11-08) and moved here. Soft dependencies, all resolved lazily so a
missing one never stops CoachBate from loading:
  - ComfyUI's native RelayVSR (comfy_extras.nodes_wan RelayVSRConditioning / VSRDecode)
  - ComfyUI_Nvidia_VFX_Nodes (RTXVideoFrameGeneration, RTXTrueHDR)
  - ComfyUI-DLSS5-Enhancer (DLSS5EnhanceImages, DLSS5_SETTINGS type)
  - ffmpeg / ffprobe on PATH, built with NVENC
"""

import json
import math
import contextlib
import dataclasses
import hashlib
import inspect
import os
from pathlib import Path
import queue
import threading
import shutil
import subprocess
import tempfile
import time
from fractions import Fraction
from itertools import chain

import numpy as np
import torch

import folder_paths
from comfy import model_management
from comfy_api.latest import InputImpl, io, ui

try:
    from .filename_tokens import expand_date_tokens
except ImportError:  # loaded as a top-level module (tests)
    from filename_tokens import expand_date_tokens


JOB = io.Custom("RELAY_VIDEO_JOB")
SETTINGS = io.Custom("DLSS5_SETTINGS")  # must match ComfyUI-DLSS5-Enhancer's type name
SCALES = {"2x": 2, "4x": 4}  # RelayVSR ships native 2x and 4x models
MAX_OUTPUT = (3840, 2160)  # output cap (long, short edge); a bigger source is downscaled first
CODECS = {"HEVC NVENC": "hevc_nvenc", "AV1 NVENC": "av1_nvenc", "H264 NVENC": "h264_nvenc"}
CREATE_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
# chunk_frames: "auto" / "max" are sized from free system RAM when the job is
# planned; the numbers are fixed sizes. Only RAM limits a chunk: frame
# generation, DLSS5 and the RelayVSR Flash decode all work one frame at a time on
# the GPU and write to CPU tensors, so VRAM depends on resolution, not length.
CHUNK_CHOICES = ["auto", "max", "60", "120", "150", "300", "450", "600", "900", "1200", "1800", "2400", "3600"]
AUTO_RAM_SHARE = 0.6        # auto: use this share of the RAM that is free right now...
AUTO_CHUNK_CAP = 1200       # ...and stop here: past it the per-chunk overhead is ~1%
MAX_RAM_RESERVE = 4 * 2**30  # max: everything free except this much
RAM_MARGIN = 1.15           # allocator slack and short-lived per-frame copies
DECODE_GROUP_BYTES = 1.5 * 2**30  # RelayVSR decode: output buffer per streamed group of 15-frame windows
DECODE_GROUP_MAX = 8        # windows per group, at most
CATEGORY = "CoachBate/RelayVSR Long Video"
LOG = "[CoachBate RelayVSR Long Video]"
# Developer aid: set to a folder and every chunk writes a cProfile file there
# (chunk_0000.prof ...), read with pstats. Unset in normal use.
PROFILE_DIR = os.environ.get("COACHBATE_RELAYVSR_PROFILE", "")

# Which pack provides each node we call into, for a useful error when it's missing.
_PROVIDERS = {
    "RTXVideoFrameGeneration": "ComfyUI_Nvidia_VFX_Nodes",
    "RTXTrueHDR": "ComfyUI_Nvidia_VFX_Nodes",
    "DLSS5EnhanceImages": "ComfyUI-DLSS5-Enhancer",
}


def _node_class(name):
    import nodes  # ComfyUI's nodes module (absolute import), resolved per call
    cls = nodes.NODE_CLASS_MAPPINGS.get(name)
    if cls is None:
        raise RuntimeError(f"Node '{name}' is not installed. Install {_PROVIDERS.get(name, 'the pack that provides it')} "
                           f"or turn that option off in the Plan node.")
    return cls


def _relay_nodes():
    try:
        from comfy_extras.nodes_wan import RelayVSRConditioning, VSRDecode
    except ImportError as error:
        raise RuntimeError("This ComfyUI has no native RelayVSR nodes (RelayVSRConditioning / VSRDecode). "
                           "Update ComfyUI.") from error
    return RelayVSRConditioning, VSRDecode


def command(args):
    result = subprocess.run(args, capture_output=True, creationflags=CREATE_FLAGS)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", "replace")[-6000:])
    return result.stdout


def executable(name):
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"{name} is not on PATH. Install FFmpeg with NVENC support.")
    return path


def probe(path):
    return json.loads(command([executable("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))


def resolve_source(value):
    path = Path(value.strip().strip('"'))
    if not path.is_absolute():
        path = Path(folder_paths.get_annotated_filepath(str(path)))
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    return path.resolve()


# A job's work folder: <temp>/_relayvsr_work, which ComfyUI wipes at every start, or
# <output>/_relayvsr_work with keep_chunks on, which survives a crash or restart.
WORK_DIR_NAME = "_relayvsr_work"
_PAUSE = threading.Event()  # set by POST /coachbate/relayvsr/pause; checked after each chunk
_RUNNING = threading.Event()  # a RelayVSR upscale is processing chunks right now


def work_root(keep=False):
    base = folder_paths.get_output_directory() if keep else folder_paths.get_temp_directory()
    return Path(base).resolve() / WORK_DIR_NAME


def work_roots():
    return [work_root(False), work_root(True)]


def job_workdir(key, keep):
    """Where job `key` works: an earlier run's folder if there is one (in either
    root, so toggling keep_chunks still resumes), else a new one in
    work_root(keep). keep_chunks on moves a temp folder to the output folder, so
    a restart no longer wipes it."""
    wanted = work_root(keep) / key
    if (wanted / "job.json").is_file():
        return wanted
    other = work_root(not keep) / key
    if (other / "job.json").is_file():
        if not keep:
            return other  # leave it where it is; the join deletes it anyway
        wanted.parent.mkdir(parents=True, exist_ok=True)
        if wanted.exists():
            shutil.rmtree(wanted, ignore_errors=True)  # a manifest-less leftover
        print(f"{LOG} keep_chunks is on: moving the earlier run's chunks to {wanted}")
        shutil.move(str(other), str(wanted))
        try:
            other.parent.rmdir()
        except OSError:
            pass
    return wanted


def _stable(value):
    """Settings value -> text that is the same on every run (no object ids)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return json.dumps(dataclasses.asdict(value), sort_keys=True, default=str)
    return json.dumps(value, sort_keys=True, default=str)


def work_key(source, settings):
    """Name of a job's work folder: the source's name plus a hash of the source
    (path, size and modification time; for an images source, its shape and a few
    sampled frames) and every setting that changes the frames or the encode. Same
    video + same settings = same folder, so a stopped, paused or crashed job
    picks up where it left off. The chunk size is not part of it: a resumed job
    keeps the size its first run chose."""
    digest = hashlib.sha1()
    if torch.is_tensor(source):
        digest.update(repr(tuple(source.shape)).encode())
        for i in sorted({0, source.shape[0] // 2, source.shape[0] - 1}):
            digest.update(source[i, ::16, ::16].float().cpu().numpy().tobytes())
        name = "images"
    else:
        path = Path(str(source).strip().strip('"'))
        stat = path.stat()
        digest.update(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode())
        name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in path.stem)[:40].strip() or "video"
    for key in sorted(settings):
        digest.update(f"|{key}={_stable(settings[key])}".encode())
    return f"{name}_{digest.hexdigest()[:10]}"


def unfinished_jobs():
    """Work folders left by stopped, paused or crashed jobs, and chunks kept by
    keep_chunks -> [{name, chunks, done, bytes, source, kept}] (kept: in the
    output folder, which a restart does not wipe)."""
    jobs = []
    folders = [(folder, root == work_root(True)) for root in work_roots() if root.is_dir() for folder in sorted(root.iterdir())]
    for folder, kept in folders:
        manifest = folder / "job.json"
        if not folder.is_dir() or not manifest.is_file():
            continue
        try:
            job = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            job = {}
        done = sum(1 for i in range(int(job.get("chunks", 0))) if (folder / f"chunk_{i:07d}.mp4").is_file())
        size = sum(f.stat().st_size for f in folder.iterdir() if f.is_file())
        jobs.append(dict(name=folder.name, chunks=int(job.get("chunks", 0)), done=done, bytes=size,
                         source=Path(job.get("source", "")).name, kept=kept))
    return jobs


def discard_jobs(names):
    """Delete these work folders (direct children of either work root only)."""
    removed = []
    for root in work_roots():
        for name in names:
            folder = (root / str(name)).resolve()
            if folder.parent != root or not folder.is_dir():
                continue
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(folder.name)
        try:
            root.rmdir()  # only if now empty
        except OSError:
            pass
    return removed


def chunk_done(job, index):
    """A finished chunk from an earlier run of this job: encodes are written as
    .partial and renamed when complete, and the frame count is checked."""
    path = Path(job["workdir"]) / f"chunk_{index:07d}.mp4"
    if not path.is_file():
        return None
    _, _, count, _ = chunk_window(job, index)
    try:
        stream = next(s for s in probe(path)["streams"] if s["codec_type"] == "video")
        if int(stream.get("nb_frames", -1)) == count:
            return path
    except Exception:  # noqa: BLE001 - unreadable: redo it
        pass
    path.unlink(missing_ok=True)
    return None


def _clock(seconds):
    seconds = int(round(max(0, seconds)))
    h, m, s = seconds // 3600, seconds // 60 % 60, seconds % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class JobProgress:
    """One progress bar for a whole all-in-one job, plus a status line on the node.
    The bar runs over every chunk; inside a chunk each stage has a weight (its
    share of the chunk's time), measured after every chunk so the bar moves at a
    steady speed and the time left is honest. While the job runs, every inner
    ComfyUI progress bar (the RelayVSR sampler's blocks, DLSS5's frames, the
    Flash decode's frames) reports into the stage it belongs to instead of
    replacing the node's bar with its own 0..100%. Chunks finished by an earlier
    run count as done but not toward the speed."""

    LABELS = {"read": "reading", "dlss": "DLSS5", "relay": "RelayVSR", "out": "upscaling + encoding"}
    # Share of the whole job the whole-video frame generation pass takes, from
    # the 2026-11-21 runs (FILM ~20-40% of a frame-generation-first job, RTX ~5%).
    PREPASS_SHARE = {"FILM": 0.3, "RTX": 0.05}
    # Starting shares of a chunk's time, from the 2026-11-20 measurements.
    DEFAULTS = {"read": 0.08, "dlss": 0.35, "relay": 0.2, "out": 0.7}

    def __init__(self, job, skipped=(), prepass=False):
        import comfy.utils
        self.utils = comfy.utils
        self.job = job
        # prepass: the whole-video frame generation pass (generate_whole_video)
        # still has to run; it takes the first PREPASS_SHARE of the bar.
        self.share = self.PREPASS_SHARE.get(job.get("frame_generator", "RTX"), 0.1) if prepass else 0.0
        self.pre_fraction, self.in_prepass = 0.0, False
        self.stages = ["read"] + (["dlss"] if job["dlss"] else []) + (["relay"] if job.get("relay", True) else []) + ["out"]
        self.weights = {name: self.DEFAULTS[name] for name in self.stages}
        self.own = [segment_bounds(job, i)[1] - segment_bounds(job, i)[0] for i in range(job["chunks"])]
        self.done = sum(self.own[i] for i in skipped)
        self.earlier = len(skipped)
        self.index, self.stage, self.fraction_in_stage = None, None, 0.0
        self.started = time.monotonic()
        self.stage_started, self.seconds = 0.0, {}
        self.sent, self.shown = 0.0, 0
        try:
            from comfy_execution.utils import get_executing_context
            self.node_id = get_executing_context().node_id
        except Exception:  # noqa: BLE001 - outside an execution (tests)
            self.node_id = None
        self.hook = comfy.utils.PROGRESS_BAR_HOOK
        self.base = self.fraction()  # done by earlier runs: not part of this run's speed

    def __enter__(self):
        self.utils.PROGRESS_BAR_HOOK = self._inner  # bars created during the job report here
        self.send("starting", force=True)
        return self

    def __exit__(self, *exc):
        self.utils.PROGRESS_BAR_HOOK = self.hook
        return False

    def _inner(self, value, total, preview=None, prompt_id=None, node_id=None):
        model_management.throw_exception_if_processing_interrupted()
        if self.stage in ("dlss", "relay") and total:
            self.advance(value / total)

    def begin_prepass(self):
        self.in_prepass = True
        self.send(force=True)

    def prepass_progress(self, fraction):
        self.pre_fraction = max(self.pre_fraction, min(1.0, fraction))
        self.send()

    def end_prepass(self):
        self.in_prepass, self.pre_fraction = False, 1.0
        self.send(force=True)

    def begin_chunk(self, index):
        self.index, self.seconds = index, {}

    def begin(self, stage):
        now = time.monotonic()
        if self.stage is not None:
            self.seconds[self.stage] = now - self.stage_started
        self.stage, self.fraction_in_stage, self.stage_started = stage, 0.0, now
        self.send()

    def advance(self, fraction):
        self.fraction_in_stage = max(self.fraction_in_stage, min(1.0, fraction))
        self.send()

    def end_chunk(self):
        self.seconds[self.stage] = time.monotonic() - self.stage_started
        total = sum(self.seconds.values())
        if total > 0:  # this chunk's real shares, blended with what we believed
            for name in self.stages:
                self.weights[name] = 0.3 * self.weights[name] + 0.7 * self.seconds.get(name, 0.0) / total
        self.done += self.own[self.index]
        self.stage, self.fraction_in_stage = None, 0.0
        self.send(force=True)

    def fraction(self):
        if self.stage is None:
            within = 0.0
        else:
            weight = sum(self.weights.values()) or 1.0
            position = self.stages.index(self.stage)
            within = (sum(self.weights[s] for s in self.stages[:position])
                      + self.weights[self.stage] * self.fraction_in_stage) / weight
        frames = self.done + (self.own[self.index] * within if self.index is not None and self.stage else 0)
        chunks = min(1.0, frames / max(1, self.job["frames"]))
        return self.share * self.pre_fraction + (1 - self.share) * chunks

    def text(self, state=None):
        f = self.fraction()
        elapsed = time.monotonic() - self.started
        this_run = f - self.base
        lines = []
        if state:
            lines.append(state)
        elif self.in_prepass:
            lines.append(f"{self.job.get('frame_generator', 'RTX')} frame generation, whole video · {f * 100:.0f}%")
        elif self.index is not None and self.stage:
            lines.append(f"Chunk {self.index + 1}/{self.job['chunks']} · {self.LABELS[self.stage]} · {f * 100:.0f}%")
        else:
            lines.append(f"{f * 100:.0f}%")
        if state and state.startswith("Done"):
            return state
        timing = f"{_clock(elapsed)} elapsed"
        if this_run > 0.02 and f < 1:
            left = elapsed / this_run * (1 - f)
            timing += f" · ~{_clock(left)} left · ~{_clock(elapsed + left)} total"
        lines.append(timing)
        if self.earlier:
            lines.append(f"resumed: {self.earlier} chunk{'s' if self.earlier > 1 else ''} done earlier")
        return "\n".join(lines)

    def send(self, state=None, force=False):
        now = time.monotonic()
        if not force and now - self.sent < 0.5:
            return
        self.sent = now
        value = int(self.fraction() * 1000)
        if self.hook is not None:
            self.shown = max(self.shown, value)  # never backwards
            self.hook(self.shown, 1000, None, node_id=self.node_id)
        if self.node_id is not None:
            try:
                from server import PromptServer
                PromptServer.instance.send_progress_text(self.text(state), self.node_id)
            except Exception:  # noqa: BLE001 - no server (tests)
                pass


def next_free(path):
    """path, or path with _2, _3, ... before the suffix: the first that does not exist."""
    base = Path(path)
    path, n = base, 1
    while path.exists() or path.with_suffix(".partial.mp4").exists():
        n += 1
        path = base.with_name(f"{base.stem}_{n}{base.suffix}")
    return path


def fit_source(width, height, factor):
    """Source size to process at (even) so that `factor` times it fits
    MAX_OUTPUT (4K; long edge 3840, short 2160, either orientation). Smaller
    sources keep their size. The downscale happens when each chunk is decoded
    (read_chunk: ffmpeg lanczos from the original frames)."""
    long_edge, short_edge = MAX_OUTPUT
    limit_w, limit_h = (long_edge, short_edge) if width >= height else (short_edge, long_edge)
    fit = min(1.0, limit_w / (width * factor), limit_h / (height * factor))
    return max(2, int(width * fit) // 2 * 2), max(2, int(height * fit) // 2 * 2)


def _even(value):
    """DLSS5's own rounding of an output size (ComfyUI-DLSS5-Enhancer settings._even)."""
    return max(2, int(math.floor(value / 2.0 + 0.5)) * 2)


def job_dimensions(width, height, relay_scale, relay=True, dlss_factor=1.0):
    """-> (in_w, in_h, mid_w, mid_h, out_w, out_h, scale).
    in:  the source size processed (even; downscaled when needed for the cap)
    mid: DLSS5's output = RelayVSR's input (in x dlss_factor, DLSS5's rounding)
    out: the final size (mid x the RelayVSR scale; with RelayVSR off, mid)
    DLSS5 may upscale ahead of RelayVSR (1.5x then 2x = 3x); the 4K cap
    (MAX_OUTPUT) applies to the result of both."""
    scale = SCALES[relay_scale] if relay else 1
    in_w, in_h = fit_source(width, height, dlss_factor * scale)
    long_edge, short_edge = MAX_OUTPUT
    while True:
        mid_w, mid_h = (_even(in_w * dlss_factor), _even(in_h * dlss_factor)) if dlss_factor != 1 else (in_w, in_h)
        out_w, out_h = mid_w * scale, mid_h * scale
        if (max(out_w, out_h) <= long_edge and min(out_w, out_h) <= short_edge) or min(in_w, in_h) <= 2:
            return in_w, in_h, mid_w, mid_h, out_w, out_h, scale
        # DLSS5 rounded up past the cap: step the source down until it fits
        in_w, in_h = max(2, in_w - 2), max(2, round(in_h * (in_w - 2) / in_w / 2) * 2)


def dimensions(width, height, relay_scale):
    """-> (in_w, in_h, out_w, out_h, scale). Relay runs at the source size (rounded
    down to even, as NVENC and the RTX filters need, and downscaled if `scale`
    times it would pass MAX_OUTPUT) and the output is exactly `scale` times that.
    ComfyUI pads its own model patches, so the source need not be a multiple of 64."""
    scale = SCALES[relay_scale]
    in_w, in_h = fit_source(width, height, scale)
    return in_w, in_h, in_w * scale, in_h * scale, scale


def cfr_seek_args(source, fps, start_frame):
    """ffmpeg input + CFR filter prefix shared by read_chunk and count_cfr_frames,
    so the frame count the plan relies on is exactly what chunk decoding yields."""
    start_time = start_frame / float(Fraction(fps))
    return (["-copyts", "-start_at_zero", "-ss", f"{max(0, start_time - 2):.12f}", "-i", source,
             "-map", "0:v:0", "-an", "-sn", "-dn"],
            f"fps={fps}:start_time={start_time:.12f}")


def count_cfr_frames(source, fps, estimate):
    """Real CFR frame count. duration * fps can overshoot by a frame or two
    (non-integer / variable frame rates, stream duration rounding), and the last
    chunk then hits end of file. Decode only the last few seconds, through the
    same filter the chunks use, at a 2x2 size, and count what comes out."""
    back = int(math.ceil(float(Fraction(fps)) * 3)) + 2
    start = max(0, estimate - back)
    seek, fps_filter = cfr_seek_args(source, fps, start)
    out = command([executable("ffmpeg"), "-v", "error", "-nostdin", *seek,
                   "-vf", fps_filter + ",scale=2:2", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"])
    return start + len(out) // 4


def chunk_bytes_per_frame(in_w, in_h, out_w, out_h, element_size=4, streamed=False, mid_w=None, mid_h=None, dlss=True):
    """Peak RAM one source frame of a chunk costs, float RGB. Frame generation runs
    last and streams (generate_frames), so it adds nothing per frame.
    streamed (RelayVSR on): the decode streams its output to frame generation and
    the encoder a group of windows at a time (decode_stream), so a chunk only
    holds source-size frames: the decoded source and the DLSS5 batch the decode
    reads. The output group is a fixed cost (decode_group_bytes).
    Not streamed (RelayVSR off): DLSS5 writes every frame of the chunk at output
    size before encoding.
    dlss=False: no DLSS5 batch; RelayVSR conditioning only copies every 15th
    frame (its keyframes), so the chunk holds the read batch and little else.
    (Frame generation before the upscale runs once over the whole video,
    generate_whole_video, so it costs a chunk nothing either.)"""
    mid = (mid_w or in_w) * (mid_h or in_h)
    if streamed:  # the decoded source + the DLSS5 batch the decode reads (mid: DLSS5's output size)
        second = mid if dlss else in_w * in_h / 15
        return int(3 * element_size * (in_w * in_h + second) * RAM_MARGIN)
    return int(3 * element_size * (out_w * out_h + in_w * in_h) * RAM_MARGIN)


def decode_group_windows(out_w, out_h, element_size=4):
    """How many 15-frame RelayVSR decode windows to decode per call: as many as
    fit DECODE_GROUP_BYTES of output, 1 to DECODE_GROUP_MAX."""
    window = 15 * out_w * out_h * 3 * element_size
    return max(1, min(DECODE_GROUP_MAX, int(DECODE_GROUP_BYTES // window)))


def decode_group_bytes(out_w, out_h, windows, element_size=4):
    """RAM one streamed decode group holds (its output frames), plus slack."""
    return int((15 * windows + 1) * out_w * out_h * 3 * element_size * RAM_MARGIN)


def decode_plan(frames, offset, count, windows):
    """Which RelayVSR decode calls a chunk needs to output frames
    [offset, offset + count) of its `frames` processed frames.
    The Flash decoder works in windows between keyframes (every 15th frame, plus
    the last); each window starts with an empty history and is conditioned only
    on the keyframe latents on either side, so a run of windows decodes exactly
    as it does inside a whole-chunk decode. A run starting at window w > 0 also
    re-outputs keyframe w (the whole decode outputs it with window w - 1), so
    that first frame is dropped. Windows holding no wanted frame (the context)
    are skipped. -> [(k0, k1, f0, f1, a, b)]: decode latent keyframes k0..k1 with
    frames f0..f1, keep rows a:b of the decoded frames."""
    from comfy.ldm.wan.model_vsr import relay_keyframes
    keys = relay_keyframes(frames)
    count_windows = max(1, len(keys) - 1)
    lo, hi = offset, offset + count
    plan = []
    for w0 in range(0, count_windows, windows):
        w1 = min(w0 + windows, count_windows)
        f0, f1 = keys[w0], keys[min(w1, len(keys) - 1)]
        first = f0 if w0 == 0 else f0 + 1  # first frame this run outputs
        if f1 < lo:
            continue
        if first >= hi:
            break
        a, b = max(lo, first) - f0, min(hi, f1 + 1) - f0
        if b > a:
            plan.append((w0, min(w1, len(keys) - 1), f0, f1, a, b))
    return plan


def _decode_on_device(vae, latent, lq_images, detail):
    """The Flash decode with its output buffer in VRAM: [frames, h, w, 3] on the
    GPU, or None when the VAE can't (then use vae.decode). VAE.decode always
    writes to CPU memory, and frame generation / YUV conversion then copied every
    4K frame (~100 MB float32) straight back, which kept the GPU waiting on
    transfers. Same model loading and memory reservation as VAE.decode."""
    flash = getattr(vae, "first_stage_model", None)
    if not getattr(flash, "comfy_has_chunked_io", False) or model_management.is_device_cpu(vae.device):
        return None
    import comfy.model_prefetch
    shape = flash.decode_output_shape(latent.shape, lq_images=lq_images, detail=detail)
    out_bytes = math.prod(shape) * torch.finfo(vae.vae_output_dtype()).bits // 8
    with model_management.cuda_device_context(vae.device):
        with comfy.model_prefetch.pause_malloc_graph():
            model_management.load_models_gpu([vae.patcher], memory_required=vae.memory_used_decode(latent.shape, vae.vae_dtype) + out_bytes,
                                             force_full_load=vae.disable_offload)
        try:
            out = torch.empty(shape, device=vae.device, dtype=vae.vae_output_dtype())
            flash.decode(latent.to(device=vae.device, dtype=vae.vae_dtype), lq_images=lq_images, detail=detail, output_buffer=out)
        except torch.OutOfMemoryError:
            out = None
            model_management.soft_empty_cache()
            return None
        vae.process_output(out)
    return out[0].movedim(0, -1)


def decode_stream(vae, latent, images, detail, offset, count, windows):
    """Yield the decoded frames [offset, offset + count) a run of windows at a
    time, so a chunk never holds all its output frames (see decode_plan). Frames
    stay on the GPU when the VAE allows it (_decode_on_device)."""
    on_device = True
    for k0, k1, f0, f1, a, b in decode_plan(images.shape[0], offset, count, windows):
        part, lq = latent[:, :, k0:k1 + 1], images[f0:f1 + 1]
        decoded = _decode_on_device(vae, part, lq, detail) if on_device else None
        if decoded is None:
            on_device = False  # out of VRAM once: stay on the CPU path for this chunk
            decoded = vae.decode(part, vae_options={"lq_images": lq, "detail": detail})[0]
        yield decoded[a:b]
        del decoded


def generate_frames(groups, multiplier, keep):
    """RTX frame generation over a stream of frame groups ([k, h, w, 3] tensors,
    in order): yields each frame preceded by its multiplier - 1 in-betweens (none
    before the very first), at most `keep` frames in all. One NVIDIA effect is
    loaded for the whole stream, and generated frames stay on the GPU for the
    YUV conversion. (The RTX Video Frame Generation node loads an effect per call
    and writes its whole output batch to CPU RAM, which at 4K is several GB per
    decode group.) Same SDK settings that node used here: HIGH, automatic shot
    change detection, 8-bit RGB."""
    try:
        import nvvfx
    except ImportError as error:
        raise RuntimeError("Frame generation needs NVIDIA's nvvfx package: install ComfyUI_Nvidia_VFX_Nodes, "
                           "or set the framerate multiplier to 1.") from error
    device = model_management.get_torch_device()
    if device.type != "cuda":
        raise RuntimeError("RTX frame generation needs a CUDA device.")
    emitted, previous, loaded = 0, None, False
    with torch.cuda.device(device), nvvfx.VideoFrameGeneration(
            mode=nvvfx.VideoFrameGeneration.Mode["HIGH"], automatic_shot_change_detection_enabled=True,
            device=device.index if device.index is not None else torch.cuda.current_device(),
            image_encoding=nvvfx.ImageEncoding.RGB8) as effect:
        for group in groups:
            for image in group:
                model_management.throw_exception_if_processing_interrupted()
                image = image.to(device=device, dtype=torch.float32)
                current = image.movedim(-1, 0).contiguous()
                if not loaded:
                    effect.input_width, effect.input_height = image.shape[1], image.shape[0]
                    effect.frame_multiplier = multiplier
                    effect.load()
                    loaded = True
                frames = []
                if previous is not None:
                    for frame_index in range(1, multiplier):
                        result = effect.run(previous, current, frame_index=frame_index, shot_change=False)
                        frames.append(torch.from_dlpack(result.image).clone().movedim(0, -1))
                frames.append(image)
                previous = current
                batch = torch.stack(frames)[:keep - emitted]
                emitted += len(batch)
                yield batch
                if emitted >= keep:
                    return


FRAME_GENERATORS = ["RTX", "FILM"]


def film_model_choices():
    try:
        names = folder_paths.get_filename_list("frame_interpolation")
    except KeyError:  # a ComfyUI without the frame_interpolation folder
        names = []
    return names or ["film_net_fp16.safetensors"]


def load_film(model_name):
    """The FILM model, loaded the way ComfyUI's Load Frame Interpolation Model does."""
    try:
        from comfy_extras.nodes_frame_interpolation import FrameInterpolationModelLoader
    except ImportError as error:
        raise RuntimeError("FILM needs a ComfyUI with the core frame interpolation nodes "
                           "(Load Frame Interpolation Model); update ComfyUI or use RTX.") from error
    return FrameInterpolationModelLoader.execute(model_name=model_name).result[0]


def film_frames(groups, multiplier, keep, interp_model):
    """FILM frame interpolation over a stream of frame groups; same contract as
    generate_frames (each frame preceded by its multiplier - 1 in-betweens, none
    before the first, at most `keep` frames). Same model calls as ComfyUI's Run
    Frame Interpolation Model node (FrameInterpolate): flow computed once per pair
    for every timestep, each frame's features reused as the next pair's first
    frame. The node takes a whole batch and writes its whole output to CPU RAM;
    here frames stream and stay on the GPU. FILM has no shot-change detection
    (RTX does): a cut gets in-betweens that blend the two shots."""
    net, device, dtype = interp_model.model, interp_model.load_device, interp_model.model_dtype()
    align = getattr(net, "pad_align", 1)
    t_values = [t / multiplier for t in range(1, multiplier)]
    emitted, previous, previous_features = 0, None, None

    def prepare(image):
        # exactly the node's layout (a strided view of [1, h, w, 3]): another
        # layout picks other conv kernels and the result drifts by ~1e-3
        frame = image[None].movedim(-1, 1).to(device=device, dtype=dtype)
        if align > 1:
            from comfy.ldm.common_dit import pad_to_patch_size
            frame = pad_to_patch_size(frame, (align, align), padding_mode="reflect")
        return frame

    for group in groups:
        # Cheap when FILM is still loaded; the decode between groups may have evicted it.
        model_management.load_models_gpu([interp_model], memory_required=net.memory_used_forward(group.shape, dtype))
        for image in group:
            model_management.throw_exception_if_processing_interrupted()
            image = image.to(device=device, dtype=torch.float32)
            height, width = image.shape[:2]
            current = prepare(image)
            with torch.inference_mode():
                features = net.extract_features(current)
                frames = [image[None]]
                if previous is not None:
                    cache = {"img0": previous_features, "img1": features}
                    try:
                        mids = net.forward_multi_timestep(previous, current, t_values, cache=cache)
                    except model_management.OOM_EXCEPTION:  # one timestep at a time
                        model_management.soft_empty_cache()
                        mids = torch.cat([net(previous, current, timestep=t, cache=cache) for t in t_values])
                    mids = mids[:, :, :height, :width].float().clamp_(0.0, 1.0).movedim(1, -1)
                    frames.insert(0, mids)
            previous, previous_features = current, features
            batch = torch.cat(frames)[:keep - emitted]
            emitted += len(batch)
            yield batch
            if emitted >= keep:
                return


def frame_generator(job, interp_model=None):
    """The job's frame generator: (groups, keep) -> stream of frame batches."""
    if job.get("frame_generator") == "FILM":
        if interp_model is None:
            raise ValueError("This job uses FILM frame generation but no FILM model was loaded.")
        return lambda groups, keep: film_frames(groups, job["multiplier"], keep, interp_model)
    return lambda groups, keep: generate_frames(groups, job["multiplier"], keep)


def frame_count(path):
    """Frames in a file's first video stream, counted from its packets (a NUT
    file carries no nb_frames)."""
    out = command([executable("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_packets",
                   "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)])
    try:
        return int(out.decode().strip().split(",")[0])
    except ValueError:
        return -1


def source_frames(source, fps, width, height, count, batch=16):
    """Stream `count` CFR frames of a video as float [k, h, w, 3] CPU batches,
    through the same filters read_chunk uses."""
    seek, fps_filter = cfr_seek_args(source, fps, 0)
    args = [executable("ffmpeg"), "-v", "error", "-nostdin", *seek, "-vf",
            f"{fps_filter},scale={width}:{height}:flags=lanczos+accurate_rnd+full_chroma_int,setsar=1", "-frames:v", str(count),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    size = width * height * 3
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=errors, creationflags=CREATE_FLAGS)
        try:
            for start in range(0, count, batch):
                n = min(batch, count - start)
                data = process.stdout.read(size * n)
                if len(data) != size * n:
                    raise RuntimeError(f"Video ended near frame {start + len(data) // size}; expected {count}.")
                yield torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy()).reshape(n, height, width, 3).float().div_(255)
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode("utf-8", "replace")[-4000:])
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
            process.wait()


def generate_whole_video(job, interp_model=None, on_progress=None):
    """Frame generation before the upscale, once over the whole video at source
    size: job["prepass"]'s source -> job["source"] (lossless FFV1 in NUT at m x
    the FPS, (N - 1) x m + 1 frames). The chunks then upscale that file like any
    other video, so nothing is generated twice (a chunk's context frames used to
    be) and a chunk holds no generated frames: with a little free RAM the chunks
    were 15 frames, each running FILM, RelayVSR and the decode over 15 more
    context frames (2026-11-29, a 15 s clip in 25 chunks). Kept until the join,
    so a resumed job reuses it."""
    pre = job["prepass"]
    path, total = Path(job["source"]), job["frames"]
    if path.is_file() and frame_count(path) == total:
        print(f"{LOG} Reusing {path.name} ({total} frames) from the earlier run")
        return path
    started = time.monotonic()
    w, h = job["input_width"], job["input_height"]
    partial = path.with_name(path.stem + ".partial.nut")
    args = [executable("ffmpeg"), "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s:v", f"{w}x{h}", "-r", job["fps"], "-i", "pipe:0",
            "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "16", "-pix_fmt", "bgr0", "-f", "nut", str(partial)]
    generate = frame_generator(dict(job, multiplier=pre["multiplier"]), interp_model)
    written = 0
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=errors, creationflags=CREATE_FLAGS)
        try:
            for batch in generate(source_frames(pre["source"], pre["fps"], w, h, pre["frames"]), total):
                model_management.throw_exception_if_processing_interrupted()
                process.stdin.write(batch.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy().tobytes())
                written += len(batch)
                if on_progress:
                    on_progress(written / total)
            process.stdin.close()
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode("utf-8", "replace")[-4000:])
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
    if written != total:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Frame generation made {written} frames, expected {total}.")
    os.replace(partial, path)
    print(f"{LOG} {job.get('frame_generator', 'RTX')} frame generation x{pre['multiplier']}, whole video at "
          f"{w}x{h}: {total} frames in {time.monotonic() - started:.1f}s")
    return path


def resolve_chunk_frames(choice, frames, context_frames, bytes_per_frame, available, fixed=0):
    """chunk_frames widget value -> (source frames per chunk, how it was chosen).
    A number is used as given; auto / max fit the chunk (plus its context and
    endpoint frames) into the RAM that is free now, less `fixed` bytes that do
    not grow with the chunk. Always a multiple of 15."""
    whole = max(15, math.ceil(frames / 15) * 15)
    choice = str(choice).strip().lower()
    if choice not in ("auto", "max"):
        return min(max(15, math.ceil(int(choice) / 15) * 15), whole), ""
    budget = (available * AUTO_RAM_SHARE if choice == "auto" else available - MAX_RAM_RESERVE) - fixed
    fits = int(budget // bytes_per_frame) - context_frames - 1
    chunk = fits // 15 * 15
    if choice == "auto":
        chunk = min(chunk, AUTO_CHUNK_CAP)
    note = f"{choice}: {available / 2**30:.0f} GB RAM free, {bytes_per_frame / 2**20:.0f} MB per frame"
    if chunk < 15:
        chunk = 15
        note += " - not enough free RAM, using 15; expect paging"
    return min(chunk, whole), note


def segment_bounds(job, index):
    """Source-frame range [start, end) this chunk owns, and the wider
    [read_start, read_end) decoded: previous context plus one next-frame endpoint
    so frame generation has the pair that straddles the seam."""
    start = index * job["chunk_frames"]
    end = min(start + job["chunk_frames"], job["frames"])
    read_start = max(0, start - job["context_frames"])
    read_end = min(end + 1, job["frames"])
    return start, end, read_start, read_end


def chunk_window(job, index):
    """-> (offset, upscale, count, repeat_last) for one chunk, frame generation
    running last (on the upscaled frames):
    offset   first own frame inside the read batch (after the context frames)
    upscale  frames to upscale from there: the own frames, plus the next frame
             when frame generation needs it to fill the gap after the last one
    count    output frames this chunk owns (own x multiplier)
    repeat_last  ticks the final frame is held: RTX frame generation turns N frames
             into (N-1) x m + 1, so the very last chunk is m - 1 short; holding its
             last frame keeps the duration exactly N / FPS."""
    m = job["multiplier"]
    start, end, read_start, read_end = segment_bounds(job, index)
    own = end - start
    endpoint = 1 if m > 1 and read_end > end else 0
    upscale = own + endpoint
    count = own * m
    generated = (upscale - 1) * m + 1 if m > 1 else upscale
    repeat_last = count - min(generated, count)
    if repeat_last and not (index == job["chunks"] - 1 and repeat_last == m - 1):
        raise RuntimeError(f"Chunk {index + 1} would produce {generated} frames, expected {count}.")
    if index == job["chunks"] - 1 and job.get("hold_last"):
        # A video generated before the upscale (generate_whole_video) has
        # (N - 1) x m + 1 frames; its last frame is held m - 1 ticks so the
        # duration stays N / FPS, as with frame generation last.
        count += job["hold_last"]
        repeat_last += job["hold_last"]
    return start - read_start, upscale, count, repeat_last


def read_chunk(job, index, on_frame=None):
    start, end, read_start, read_end = segment_bounds(job, index)
    w, h = job["input_width"], job["input_height"]
    count = read_end - read_start
    # Keep the global timebase and decode a short preroll. Resetting timestamps
    # at each seek changes which VFR frames the FPS filter chooses at a seam.
    seek, fps_filter = cfr_seek_args(job["source"], job["fps"], read_start)
    args = [executable("ffmpeg"), "-v", "error", "-nostdin", *seek, "-vf",
            f"{fps_filter},scale={w}:{h}:flags=lanczos+accurate_rnd+full_chroma_int,setsar=1", "-frames:v", str(count),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=errors, creationflags=CREATE_FLAGS)
        frames = torch.empty((count, h, w, 3), dtype=torch.float32)
        try:
            for i in range(count):
                model_management.throw_exception_if_processing_interrupted()
                data = process.stdout.read(w * h * 3)
                if len(data) != w * h * 3:
                    raise RuntimeError(f"Video ended at frame {read_start + i}; expected {read_end}. Check source duration/FPS.")
                frames[i].copy_(torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy()).reshape(h, w, 3))
                if on_frame:
                    on_frame((i + 1) / count)
            frames.div_(255)
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode("utf-8", "replace")[-4000:])
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
            process.wait()
    return frames


def _frame_batches(frames, size=4):
    """A tensor of frames, or an iterable of tensors (decode_stream) -> batches."""
    for part in ([frames] if torch.is_tensor(frames) else frames):
        for i in range(0, len(part), size):
            yield part[i:i + size]


def rgb_to_yuv420(x, hdr=False):
    """rgb_to_yuv420_tensor as bytes (CPU)."""
    return yuv_bytes(rgb_to_yuv420_tensor(x, hdr).cpu())


def yuv_bytes(t):
    """A CPU tensor from rgb_to_yuv420_tensor -> the raw bytes ffmpeg reads."""
    a = t.numpy()
    return (a.view(np.uint16) if a.dtype == np.int16 else a).tobytes()


def rgb_to_yuv420_tensor(x, hdr=False):
    """[n, h, w, 3] RGB in [0, 1] (any device; h, w even) -> [n, frame bytes]
    tensor on the same device holding raw planar YUV 4:2:0, frame after frame, exactly what ffmpeg reads as yuv420p (SDR: BT.709,
    8-bit limited range, three planes) or p010le (HDR: BT.2020 non-constant,
    10-bit limited range in the top bits of 16, Y plane + interleaved UV plane). Chroma is MPEG-2 sited like swscale's default:
    vertically between the two rows, horizontally on the even column ([1, 2, 1]).
    Doing this on the GPU replaces ffmpeg's single-threaded swscale conversion,
    which held NVENC to a few frames a second at 4K."""
    kr, kb = (0.2627, 0.0593) if hdr else (0.2126, 0.0722)
    x = x.clamp(0, 1)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = kr * r + (1 - kr - kb) * g + kb * b
    cb = (b - y) / (2 * (1 - kb))
    cr = (r - y) / (2 * (1 - kr))

    def subsample(c):
        c = (c[:, 0::2] + c[:, 1::2]) * 0.5                       # rows: centre
        left = torch.cat([c[:, :, :1], c[:, :, 1:-1:2]], dim=2)   # column 2k-1 (edge: 2k)
        return (left + 2 * c[:, :, 0::2] + c[:, :, 1::2]) * 0.25  # [1, 2, 1] on column 2k

    if not hdr:  # yuv420p: Y, U, V planes
        planes = [16 + 219 * y, 128 + 224 * subsample(cb), 128 + 224 * subsample(cr)]
        out = torch.cat([p.round().clamp(0, 255).flatten(1) for p in planes], dim=1)
        return out.to(torch.uint8)
    # p010le: a Y plane, then one plane of interleaved U/V pairs; 10 bits in the
    # top of each little-endian 16-bit word. Packed to int16 with the same bits
    # (two's complement) so only 2 bytes a sample cross to the CPU.
    uv = torch.stack([512 + 896 * subsample(cb), 512 + 896 * subsample(cr)], dim=-1)
    out = torch.cat([(64 + 876 * y).round().clamp(0, 1023).flatten(1), uv.round().clamp(0, 1023).flatten(1)], dim=1)
    out = out.to(torch.int32) << 6
    return torch.where(out >= 32768, out - 65536, out).to(torch.int16)


def _true_hdr(effects, hdr, luminance):
    """RTX TrueHDR loaded once (on `effects`, an ExitStack) -> batch function.
    Same SDK calls and settings as the RTX TrueHDR node (contrast 100, saturation
    100, middle gray 50, debanding on, PQ, converted to HLG with the pack's own
    pq_to_hlg), but that node creates and loads the effect on every call, ~2 s,
    and it was called every 4 frames: 30 frames of 4K HLG took 53 s."""
    try:
        import nvvfx
    except ImportError as error:
        raise RuntimeError("HDR needs NVIDIA's nvvfx package: install ComfyUI_Nvidia_VFX_Nodes, or set HDR off.") from error
    pack = inspect.getmodule(_node_class("RTXTrueHDR"))
    device = model_management.get_torch_device()
    effects.enter_context(torch.cuda.device(device))
    effect = effects.enter_context(nvvfx.TrueHDR(
        contrast=100, saturation=100, middle_gray=50, luminance=luminance, debanding_off=0,
        device=device.index if device.index is not None else torch.cuda.current_device()))
    effect.load()

    def apply(batch):
        out = []
        for image in batch:
            result = effect.run(image[..., :3].to(device=device, dtype=torch.float32).movedim(-1, 0).contiguous())
            frame = pack.unpack_rgb10a2(torch.from_dlpack(result.image).clone())
            out.append(pack.pq_to_hlg(frame, luminance) if hdr == "HLG" else frame)
        return torch.stack(out)
    return apply


def encode_chunk(job, images, index, hdr_luminance, repeat_last=0, on_frames=None):
    """images: a frame tensor, or an iterable of frame tensors encoded as they
    arrive. Returns (path, frames written including the held last frame)."""
    codec = CODECS[job["codec"]]
    hdr = job["hdr"]
    if hdr and codec == "h264_nvenc":
        raise ValueError("Choose HEVC NVENC or AV1 NVENC for 10-bit HDR.")
    path = Path(job["workdir"]) / f"chunk_{index:07d}.mp4"
    partial = path.with_suffix(".partial.mp4")
    batches = _frame_batches(images)
    first = next(batches, None)
    if first is None:
        raise RuntimeError(f"Chunk {index + 1} produced no frames.")
    batches = chain([first], batches)
    height, width = first.shape[1:3]
    # SDR: the pipeline never changes the transfer function -- ffmpeg decodes the
    # (BT.709) source straight to RGB and back -- so tag it BT.709, not sRGB.
    transfer = "arib-std-b67" if hdr == "HLG" else "smpte2084" if hdr else "bt709"
    matrix = "bt2020" if hdr else "bt709"
    primaries = "bt2020" if hdr else "bt709"
    color_space = "bt2020nc" if hdr else "bt709"
    pix_fmt = "p010le" if hdr else "yuv420p"
    tags = f"setsar=1,setparams=range=limited:color_primaries={primaries}:color_trc={transfer}:colorspace={color_space}"
    # Frames already at the output size are converted to YUV on the GPU
    # (rgb_to_yuv420); anything else (never expected) goes through swscale.
    gpu_yuv = (width, height) == (job["output_width"], job["output_height"])
    if gpu_yuv:
        filters, in_fmt = tags, pix_fmt
    else:
        filters = (f"scale={job['output_width']}:{job['output_height']}:flags=lanczos:in_range=full:out_range=tv:out_color_matrix={matrix},"
                   f"format={pix_fmt},{tags}")
        in_fmt = "rgb48le" if hdr else "rgb24"
    args = [executable("ffmpeg"), "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", in_fmt,
            "-s:v", f"{width}x{height}", "-r", job["output_fps"], "-i", "pipe:0", "-an", "-vf", filters,
            "-c:v", codec, "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", str(job["quality"]), "-b:v", "0",
            "-bf", "0", "-g", "120", "-color_range", "tv", "-colorspace", color_space, "-color_primaries", primaries,
            "-color_trc", transfer, "-video_track_timescale", str(Fraction(job["output_fps"]).numerator)]
    if codec == "hevc_nvenc":
        args += ["-tag:v", "hvc1", "-profile:v", "main10" if hdr else "main"]
    args += [str(partial)]
    written, last = 0, None

    def held(batches):
        nonlocal last
        for batch in batches:
            last = batch[-1:]
            yield batch
        for _ in range(int(repeat_last)):  # the final frame is held this many extra ticks
            yield last

    device = model_management.get_torch_device()

    def convert(batch):
        # Quantise a whole batch on the GPU; the feeder thread copies the result to
        # the CPU on its own stream (see feed), so this thread goes straight on to
        # launching the next decode instead of waiting for the copy.
        x = batch.detach()
        if x.device.type == "cpu" and device.type != "cpu":
            x = x.to(device)
        if gpu_yuv:
            out = rgb_to_yuv420_tensor(x, bool(hdr))
            if out.is_cuda:
                event = torch.cuda.Event()
                event.record()
                return out, event
            return yuv_bytes(out)
        if hdr:
            return x.clamp(0, 1).mul(65535).round().to(torch.int32).cpu().numpy().astype("<u2").tobytes()
        return x.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy().tobytes()

    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=errors, creationflags=CREATE_FLAGS)
        # ffmpeg is fed from a thread, so the next decode group / HDR batch runs on
        # the GPU while the encoder consumes the previous one.
        pending, failure = queue.Queue(maxsize=8), []
        copy_stream = torch.cuda.Stream(device) if device.type == "cuda" else None

        def feed():
            pinned = {}  # one pinned host buffer per batch shape, reused
            try:
                while (data := pending.get()) is not None:
                    if isinstance(data, tuple):  # (GPU tensor, event): copy it here, off the main thread
                        tensor, event = data
                        host = pinned.get(tensor.shape)
                        if host is None:
                            host = pinned[tensor.shape] = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
                        with torch.cuda.stream(copy_stream):
                            copy_stream.wait_event(event)
                            host.copy_(tensor, non_blocking=True)
                        copy_stream.synchronize()
                        del tensor
                        a = host.numpy()
                        data = memoryview(a.view(np.uint16) if a.dtype == np.int16 else a)
                    process.stdin.write(data)
            except BaseException as error:  # noqa: BLE001 - reported by the producer
                failure.append(error)

        def put(data):
            while True:
                if failure:
                    raise failure[0]
                try:
                    pending.put(data, timeout=0.5)
                    return
                except queue.Full:
                    model_management.throw_exception_if_processing_interrupted()

        feeder = threading.Thread(target=feed, name="relayvsr-encode-feed", daemon=True)
        feeder.start()
        try:
            with contextlib.ExitStack() as effects:
                to_hdr = _true_hdr(effects, hdr, hdr_luminance) if hdr else None
                for batch in held(batches):
                    model_management.throw_exception_if_processing_interrupted()
                    written += len(batch)
                    if on_frames:
                        on_frames(written)
                    if to_hdr:
                        batch = to_hdr(batch)
                    put(convert(batch))
            put(None)
            feeder.join()
            if failure:
                raise failure[0]
            process.stdin.close()
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode("utf-8", "replace")[-4000:])
        except (BrokenPipeError, OSError) as error:
            errors.seek(0)
            raise RuntimeError("NVENC encode failed: " + errors.read().decode("utf-8", "replace")[-4000:]) from error
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            try:
                pending.put_nowait(None)
            except queue.Full:
                pass
            feeder.join(timeout=5)
    os.replace(partial, path)
    return path, written


def write_source_from_images(images, audio, fps, path):
    """IMAGE (+ AUDIO) -> lossless FFV1 + FLAC in NUT (exact 1/fps timestamps,
    every frame a keyframe), so the chunk reader seeks it like any video file."""
    n, h, w = images.shape[0], images.shape[1], images.shape[2]
    args = [executable("ffmpeg"), "-v", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0"]
    raw_audio = None
    if audio is not None:
        waveform = audio["waveform"][0].detach().float().cpu()  # [channels, samples]
        raw_audio = Path(path).with_suffix(".f32")
        raw_audio.write_bytes(waveform.t().contiguous().numpy().astype("<f4").tobytes())
        args += ["-f", "f32le", "-ar", str(int(audio["sample_rate"])), "-ac", str(waveform.shape[0]), "-i", str(raw_audio)]
    args += ["-map", "0:v:0", "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "16", "-pix_fmt", "bgr0"]
    if raw_audio is not None:
        args += ["-map", "1:a:0", "-c:a", "flac"]
    args += [str(path)]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=errors, creationflags=CREATE_FLAGS)
        try:
            for i in range(0, n, 16):
                model_management.throw_exception_if_processing_interrupted()
                batch = images[i:i + 16, :, :, :3].detach().cpu().clamp(0, 1).mul(255).round().to(torch.uint8)
                process.stdin.write(batch.numpy().tobytes())
            process.stdin.close()
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode("utf-8", "replace")[-4000:])
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            if raw_audio is not None:
                raw_audio.unlink(missing_ok=True)


def plan_job(video_path, relay_scale, frame_multiplier, enable_dlss, hdr, chunk_frames, context_frames, max_frames,
             codec, quality, filename_prefix, images=None, audio=None, frame_rate=0.0, relay=True, dlss_factor=1.0, key=None,
             keep_chunks=False, frame_generator="RTX", frame_gen_first=False):
    """Probe the source (or write one from IMAGE/AUDIO), size it, and write the
    job manifest into a fresh temp workdir, or with `key` (work_key) into
    output/_relayvsr_work/<key>, resuming the job already there. -> (job, summary).
    frame_multiplier: RTX frame generation factor (1 = off), applied only at
    source FPS <= 30. relay=False skips RelayVSR (DLSS5 may then upscale by
    dlss_factor). A blank filename_prefix saves <source name>_RelayVSR.mp4 in the
    output folder for a video_path source, or puts the joined video in the temp
    folder for an images source."""
    if codec not in CODECS or relay_scale not in SCALES or hdr not in ("off", "HLG", "PQ"):
        raise ValueError("Unsupported output option.")
    if hdr != "off" and codec == "H264 NVENC":
        raise ValueError("10-bit HDR requires HEVC NVENC or AV1 NVENC.")
    output_base = None
    if filename_prefix and filename_prefix.strip():
        root = Path(folder_paths.get_output_directory()).resolve()
        prefix = Path(expand_date_tokens(filename_prefix).replace("\\", "/"))
        output_base = (root / prefix).resolve()
        if prefix.is_absolute() or not output_base.is_relative_to(root):
            raise ValueError("Filename prefix must stay inside ComfyUI's output directory.")
    if images is not None:
        if not frame_rate or frame_rate <= 0:
            raise ValueError("Set the frame rate of the images input (wire the source FPS, e.g. from Get Video Components).")
        fps = Fraction(frame_rate).limit_denominator(1001)
        frames = images.shape[0] if not max_frames else min(images.shape[0], max_frames)
        if frames <= 0:
            raise ValueError("The images input is empty.")
        height, width = images.shape[1], images.shape[2]
    else:
        if not video_path.strip():
            raise ValueError("Set video_path, or connect images (+ audio, frame_rate).")
        source = resolve_source(video_path)
        info = probe(source)
        stream = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
        if stream is None:
            raise ValueError(f"No video stream in {source}.")
        if stream.get("color_transfer") in ("smpte2084", "arib-std-b67"):
            raise ValueError("This workflow expects SDR input. Tone-map an HDR source to SDR before using DLSS5 / RTX HDR.")
        fps = Fraction(stream.get("avg_frame_rate", "0/1"))
        if fps <= 0:
            fps = Fraction(stream["r_frame_rate"])
        duration = float(stream.get("duration", info["format"].get("duration", 0)))
        frames = round(duration * fps)
        if frames <= 0:
            raise ValueError("The source video has no usable duration or frame rate.")
        if not max_frames or max_frames > frames - 2 * math.ceil(float(fps) * 3):
            counted = count_cfr_frames(str(source), str(fps), frames)
            if counted != frames:
                print(f"{LOG} Frame count {counted} (duration x fps estimated {frames})")
            frames = counted
        if frames <= 0:
            raise ValueError("The source video decoded to no frames.")
        if max_frames:
            frames = min(frames, max_frames)
        width, height = stream["width"], stream["height"]
        for side in stream.get("side_data_list", []):
            if abs(side.get("rotation", 0)) % 180 == 90:
                width, height = height, width
        sar = Fraction(stream.get("sample_aspect_ratio", "1:1").replace(":", "/")) if stream.get("sample_aspect_ratio") not in (None, "N/A", "0:1") else Fraction(1)
        width = round(width * sar)
    factor = float(dlss_factor) if enable_dlss else 1.0
    in_w, in_h, mid_w, mid_h, out_w, out_h, scale = job_dimensions(width, height, relay_scale, relay, factor)
    downscaled = (in_w, in_h) != (max(2, width // 2 * 2), max(2, height // 2 * 2))
    frame_multiplier = int(frame_multiplier)
    multiplier = frame_multiplier if frame_multiplier > 1 and fps <= 30 else 1
    context_frames = max(0, math.ceil(context_frames / 15) * 15)
    import psutil
    element = torch.finfo(model_management.intermediate_dtype()).bits // 8
    frame_gen_first = bool(frame_gen_first) and multiplier > 1
    # With frame generation first the chunks upscale the generated video
    # (generate_whole_video): (N - 1) x m + 1 frames at m x the FPS, nothing
    # generated per chunk, the last frame held m - 1 ticks.
    chunked_frames = (frames - 1) * multiplier + 1 if frame_gen_first else frames
    per_frame = chunk_bytes_per_frame(in_w, in_h, out_w, out_h, element, streamed=relay, mid_w=mid_w, mid_h=mid_h,
                                      dlss=enable_dlss)
    decode_windows = decode_group_windows(out_w, out_h, element)
    fixed = decode_group_bytes(out_w, out_h, decode_windows, element) if relay else 0
    previous = None
    if key:
        workdir = str(job_workdir(key, keep_chunks))
        Path(workdir).mkdir(parents=True, exist_ok=True)
        try:
            previous = json.loads(Path(workdir, "job.json").read_text(encoding="utf-8"))
            if previous.get("key") != key or previous.get("frames") != chunked_frames:
                previous = None
        except (OSError, ValueError):
            previous = None
        if previous is None:  # chunks from an incompatible earlier plan must never be spliced in
            for stale in Path(workdir).glob("chunk_*.mp4"):
                stale.unlink(missing_ok=True)
    else:
        workdir = tempfile.mkdtemp(prefix="relayvsr_", dir=folder_paths.get_temp_directory())
    if previous:  # resume: keep the chunk boundaries the finished chunks were made with
        chunk_frames, chunk_note = previous["chunk_frames"], "chunk size of the first run"
    else:
        chunk_frames, chunk_note = resolve_chunk_frames(chunk_frames, chunked_frames, context_frames, per_frame, fixed=fixed, available=
                                                        psutil.virtual_memory().available)
    if images is not None:
        source = Path(workdir) / "source.nut"
        if previous and previous.get("source_written") and source.is_file():
            print(f"{LOG} Reusing {source.name} from the earlier run")
        else:
            started = time.monotonic()
            write_source_from_images(images[:frames], audio, fps, source)
            print(f"{LOG} Wrote {frames} input frames to {source.name} in {time.monotonic() - started:.1f}s")
    named = output_base is None and images is None
    if named:
        output = next_free(Path(folder_paths.get_output_directory()).resolve() / f"{Path(source).stem}_RelayVSR.mp4")
    elif output_base is None:
        output = Path(folder_paths.get_temp_directory()).resolve() / (Path(workdir).name + ".mp4")
    else:
        output_base.parent.mkdir(parents=True, exist_ok=True)
        output = output_base.with_name(output_base.name + "_" + Path(workdir).name + ".mp4")
    job = dict(source=str(source), temp_source=images is not None, frames=frames, fps=str(fps),
               output_fps=str(fps * multiplier), multiplier=multiplier,
               input_width=in_w, input_height=in_h, output_width=out_w, output_height=out_h, scale=scale,
               chunk_frames=chunk_frames, context_frames=context_frames, chunks=math.ceil(chunked_frames / chunk_frames),
               decode_windows=decode_windows, relay=bool(relay), dlss=enable_dlss, dlss_factor=factor, hdr="" if hdr == "off" else hdr, codec=codec, quality=quality, workdir=workdir, output=str(output),
               named=named, key=key, source_written=True, frame_generator=frame_generator, frame_gen_first=frame_gen_first)
    if frame_gen_first:
        # The chunks read the generated video; the source keeps the audio.
        job.update(prepass=dict(source=str(source), fps=str(fps), frames=frames, multiplier=multiplier),
                   source=str(Path(workdir) / "generated.nut"), audio_source=str(source), frames=chunked_frames,
                   fps=str(fps * multiplier), multiplier=1, hold_last=multiplier - 1,
                   temp_files=[str(Path(workdir) / "generated.nut")] + ([str(source)] if images is not None else []),
                   temp_source=False)
    summary = (f"{'images' if images is not None else 'file'} {width}x{height} @ {float(fps):.6g} FPS, {frames} frames -> "
               f"{f'{in_w}x{in_h} (downscaled for the 4K output cap) -> ' if downscaled else ''}"
               f"{f'DLSS5 {factor:g}x {mid_w}x{mid_h} -> ' if relay and factor != 1 else ''}"
               f"{out_w}x{out_h} @ {float(fps * multiplier):.6g} FPS; {job['chunks']} chunk{'s' if job['chunks'] > 1 else ''} of {min(chunk_frames, chunked_frames)}"
               f"{f' ({chunk_note})' if chunk_note else ''}; "
               + (f"Relay {scale}x" if relay else "RelayVSR off")
               + (f"; {frame_generator} frame generation {multiplier}x{' first, once over the whole video' if frame_gen_first else ''}"
                  if multiplier > 1 else ""))
    if frame_multiplier > 1 and multiplier == 1:
        summary += "; frame generation bypassed (source >30 FPS)"
    if previous:
        done = sum(1 for i in range(job["chunks"]) if Path(workdir, f"chunk_{i:07d}.mp4").is_file())
        summary += f"; resuming: {done} of {job['chunks']} chunks already done"
    print(f"{LOG} {summary}")
    Path(workdir, "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    return job, summary


def relay_scale_of(model, vae):
    """The upscale factor the loaded RelayVSR model and Flash VAE were built for
    (the model decides it; relay_scale only has to agree). None if unknown."""
    projection = getattr(getattr(getattr(model, "model", None), "diffusion_model", None), "lq_proj_in", None)
    model_scale = getattr(projection, "upscale_factor", None)
    if model_scale is None:
        raise ValueError("The model input is not a RelayVSR model (load relayvsr_x2_* or relayvsr_x4_* with Load Diffusion Model).")
    vae_scale = getattr(getattr(vae, "first_stage_model", None), "upscale_factor", None)
    if vae_scale is not None and vae_scale != model_scale:
        raise ValueError(f"The RelayVSR model is {model_scale}x but the Flash VAE is {vae_scale}x. Load the matching pair.")
    return int(model_scale)


def _check_relay_inputs(job, model, vae, dlss_settings):
    relay = job.get("relay", True)
    if relay:
        if model is None or vae is None:
            raise ValueError("RelayVSR needs both model and vae connected.")
        scale = relay_scale_of(model, vae)
        if scale != job["scale"]:
            raise ValueError(f"relay_scale is {job['scale']}x but the connected RelayVSR model is {scale}x. Match them.")
    if job["dlss"]:
        if dlss_settings is None:
            raise ValueError("DLSS5 is enabled but dlss_settings is not connected.")
        factor = float(dlss_settings.options.upscaling_factor)
        if abs(factor - float(job.get("dlss_factor", 1.0))) > 1e-6:
            raise ValueError(f"DLSS5 Settings is at {factor:g}x but this job was planned for {job.get('dlss_factor', 1.0):g}x. "
                             "The three-node version plans DLSS5 at 1x (DLAA / native); the all-in-one node sizes for any factor.")


def process_chunk(job, index, model, vae, dlss_settings, seed, detail, hdr_luminance, tracker=None, interp_model=None):
    if not PROFILE_DIR:
        return _process_chunk(job, index, model, vae, dlss_settings, seed, detail, hdr_luminance, tracker, interp_model)
    import cProfile
    profile = cProfile.Profile()
    try:
        return profile.runcall(_process_chunk, job, index, model, vae, dlss_settings, seed, detail, hdr_luminance, tracker, interp_model)
    finally:
        Path(PROFILE_DIR).mkdir(parents=True, exist_ok=True)
        profile.dump_stats(str(Path(PROFILE_DIR) / f"chunk_{index:04d}.prof"))


def _process_chunk(job, index, model, vae, dlss_settings, seed, detail, hdr_luminance, tracker=None, interp_model=None):
    """Decode one bounded chunk -> optional DLSS5 -> optional one-step RelayVSR
    (streamed decode) -> optional RTX frame generation on the upscaled frames ->
    optional RTX HDR -> NVENC temp MP4. Frame generation runs last (2026-11-20):
    RelayVSR and DLSS5 then only process the real frames."""
    import nodes  # ComfyUI's nodes module, for common_ksampler
    started = time.monotonic()
    if not 0 <= index < job["chunks"]:
        raise ValueError("Chunk index is outside the planned video.")
    _check_relay_inputs(job, model, vae, dlss_settings)
    print(f"{LOG} Chunk {index + 1}/{job['chunks']}")
    stages, mark = [], [time.monotonic()]

    def lap(name):
        now = time.monotonic()
        stages.append(f"{name} {now - mark[0]:.1f}s")
        mark[0] = now

    offset, upscale, count, repeat_last = chunk_window(job, index)
    generate_late = job["multiplier"] > 1  # 1 for a pre-generated video (job["prepass"])
    stage = tracker.begin if tracker else (lambda name: None)
    stage("read")
    images = read_chunk(job, index, tracker.advance if tracker else None)
    lap("read")
    if job["dlss"]:
        stage("dlss")
        images = _node_class("DLSS5EnhanceImages").execute(images=images, settings=dlss_settings, verify_neural_rendering=True)[0]
        lap("DLSS5")
    if job.get("relay", True):
        stage("relay")
        relay_conditioning, _ = _relay_nodes()
        positive, latent = relay_conditioning.execute(model=model, images=images).result
        samples = nodes.common_ksampler(model, seed, 1, 1.0, "euler", "simple", positive, positive, latent, denoise=1.0)[0]["samples"]
        del positive, latent
        lap("RelayVSR")
        # Stream the decode into the encoder a few windows at a time: a whole-chunk
        # decode holds every output frame as float32 (VSR Decode's reshape even
        # copied it), which made RAM, not VRAM, set the chunk size.
        windows = job.get("decode_windows") or decode_group_windows(job["output_width"], job["output_height"])
        frames = decode_stream(vae, samples, images, detail, offset, upscale, windows)
    else:
        frames = images[offset:offset + upscale]
    if generate_late:
        frames = frame_generator(job, interp_model)(frames, count - repeat_last)
    stage("out")
    path, written = encode_chunk(job, frames, index, hdr_luminance, repeat_last,
                                 (lambda n: tracker.advance(n / count)) if tracker else None)
    lap(("decode+" if job.get("relay", True) else "")
        + ((f"{job.get('frame_generator', 'RTX')} frame gen+") if generate_late else "")
        + ("HDR+" if job["hdr"] else "") + "encode")
    del images, frames
    if written != count:
        raise RuntimeError(f"Chunk {index + 1} encoded {written} frames, expected {count}.")
    print(f"{LOG} Saved {path.name} in {time.monotonic() - started:.1f}s ({', '.join(stages)})")
    return path


def assemble_job(job, keep_chunks):
    """Stream-copy the chunks into one MP4, restore the source audio, verify."""
    workdir = Path(job["workdir"])
    job_file = workdir / "job.json"
    pieces = [workdir / f"chunk_{i:07d}.mp4" for i in range(job["chunks"])]
    if any(not p.is_file() for p in pieces):
        raise RuntimeError("Some chunks are missing. Connect this node to Pixaroma Loop End, not directly to the chunk processor.")
    concat = workdir / "concat.txt"
    concat.write_text("".join(f"file '{p.name}'\n" for p in pieces), encoding="utf-8")
    destination = Path(job["output"]).resolve()
    roots = [Path(folder_paths.get_output_directory()).resolve(), Path(folder_paths.get_temp_directory()).resolve()]
    if job.get("named"):
        destination = next_free(destination)  # a file of that name may have appeared since the plan
    if not any(destination.is_relative_to(root) for root in roots):
        raise ValueError("Output must stay inside ComfyUI's output or temp directory.")
    partial = destination.with_suffix(".partial.mp4")
    audio_source = job.get("audio_source", job["source"])
    audio = next((s for s in probe(audio_source)["streams"] if s["codec_type"] == "audio"), None)
    audio_codec = "copy" if audio and audio["codec_name"] in ("aac", "mp3", "ac3", "eac3", "alac") else "aac"
    expected = job["frames"] * job["multiplier"] + job.get("hold_last", 0)
    duration = expected / float(Fraction(job["fps"]) * job["multiplier"])
    args = [executable("ffmpeg"), "-v", "error", "-nostdin", "-n", "-f", "concat", "-safe", "1", "-i", str(concat),
            "-i", audio_source, "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", audio_codec,
            "-t", f"{duration:.12f}", "-movflags", "+faststart", str(partial)]
    command(args)
    check = next(s for s in probe(partial)["streams"] if s["codec_type"] == "video")
    if int(check.get("nb_frames", -1)) != expected:
        raise RuntimeError(f"Joined frame count is {check.get('nb_frames')}; expected {expected}. Chunks preserved at {workdir}.")
    if job["hdr"]:
        transfer = "arib-std-b67" if job["hdr"] == "HLG" else "smpte2084"
        if check.get("color_primaries") != "bt2020" or check.get("color_transfer") != transfer or "10" not in check.get("pix_fmt", ""):
            raise RuntimeError("HDR output is missing 10-bit BT.2020/transfer metadata. Chunks preserved for inspection.")
    os.replace(partial, destination)
    destination.with_suffix(".job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    if not keep_chunks:
        # Only these exact, job-owned files are removed, after verification.
        # The manifest is already copied next to the output as .job.json.
        for piece in pieces:
            piece.unlink()
        concat.unlink()
        job_file.unlink(missing_ok=True)
        if job.get("temp_source"):
            Path(job["source"]).unlink(missing_ok=True)
        for temp in job.get("temp_files", []):
            Path(temp).unlink(missing_ok=True)
        for leftover in workdir.glob("chunk_*.partial.mp4"):  # from an interrupted run
            leftover.unlink(missing_ok=True)
        try:
            workdir.rmdir()  # only succeeds if nothing else landed in it
            if job.get("key"):
                workdir.parent.rmdir()  # _relayvsr_work, if no other job is waiting
        except OSError:
            pass
    print(f"{LOG} Finished: {destination}")
    return destination


def _source_and_option_inputs(with_scale=True):
    inputs = [
        io.String.Input("video_path", default="", multiline=False,
                        tooltip="Full path, or a filename in ComfyUI's input folder. Ignored when images are connected."),
        io.Combo.Input("relay_scale", options=list(SCALES), default="2x",
                       tooltip="Output = source size x 2 or x 4, at most 4K (3840x2160 either way round): a bigger result downscales the source first (lanczos). Use the RelayVSR model and VAE that match."),
        io.Boolean.Input("double_fps", default=True, tooltip="Automatically disabled when source FPS exceeds 30."),
        io.Boolean.Input("enable_dlss", default=True),
        io.Combo.Input("hdr", options=["off", "HLG", "PQ"], default="off"),
        io.Combo.Input("chunk_frames", options=CHUNK_CHOICES, default="auto",
                       tooltip="Source frames per chunk. Bigger is faster (each chunk reprocesses its context frames and restarts frame generation, DLSS5 and the encoder); the limit is system RAM (VRAM does not grow with chunk size). With RelayVSR on, the decode streams its output to the encoder 15 frames at a time, so a chunk holds only source-size frames; with RelayVSR off every output frame of the chunk is held as float32 until it is encoded. auto: fits the chunk in 60% of the RAM free when the job starts, at most 1200. max: uses all free RAM but 4 GB, fastest. The summary shows the size chosen."),
        io.Int.Input("context_frames", default=15, min=0, max=90, step=15, tooltip="Previous source frames reprocessed for temporal context. Rounded up to a multiple of 15."),
        io.Int.Input("max_frames", default=0, min=0, max=10000000, tooltip="0 = entire video. Set 60 for a short test."),
        io.Combo.Input("codec", options=list(CODECS), default="HEVC NVENC"),
        io.Int.Input("quality", default=18, min=0, max=51, tooltip="NVENC CQ: smaller means higher quality and larger files."),
        io.String.Input("filename_prefix", default="RelayVSR_Long/RelayVSR",
                        tooltip="Relative to ComfyUI output. %date:yyMMdd% and %NodeName.widget% are expanded."),
        io.Image.Input("images", optional=True,
                       tooltip="Frames from another node (trim, crop, resize...) instead of video_path. Written losslessly to the temp folder first. Every frame sits in RAM as float32 while upstream holds it, so this suits clips, not 30-minute videos."),
        io.Audio.Input("audio", optional=True, tooltip="Audio for the images input. Ignored with video_path (that file's own audio is used)."),
        io.Float.Input("frame_rate", default=0.0, min=0.0, max=1000.0, step=0.001, optional=True,
                       tooltip="Frame rate of the images input (required with images). Ignored with video_path."),
    ]
    return inputs if with_scale else [i for i in inputs if i.id != "relay_scale"]


def _relay_tuning_inputs():
    return [
        io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff),
        io.Float.Input("detail", default=1.0, min=0, max=1, step=0.01, tooltip="VSR Decode detail."),
        io.Int.Input("hdr_luminance", default=650, min=400, max=2000, tooltip="RTX TrueHDR peak luminance (nits); only used when hdr is on."),
    ]


ATTENTION = {"comfy kitchen attention": "comfy_kitchen_int8", "pytorch attention": "pytorch"}
_LOADED = {}  # the last RelayVSR model + Flash VAE pair, so a re-run doesn't reload them


def _default_file(names, *parts):
    """First file whose name contains every part (case-insensitive), so a new
    node starts on the matching RelayVSR file; otherwise the first in the list."""
    match = next((n for n in names if all(part in n.lower() for part in parts)), None)
    return match or (names[0] if names else "")


def _model_inputs():
    models = folder_paths.get_filename_list("diffusion_models")
    vaes = folder_paths.get_filename_list("vae")
    combo = lambda name, names, default, tip: io.Combo.Input(name, options=names, default=default, tooltip=tip)
    return [
        combo("model_x2", models, _default_file(models, "relayvsr_x2"), "RelayVSR 2x model (diffusion_models), used while '4x instead of 2x' is off."),
        combo("vae_x2", vaes, _default_file(vaes, "relayvsr", "flash", "x2"), "RelayVSR Flash VAE 2x, used while '4x instead of 2x' is off."),
        combo("model_x4", models, _default_file(models, "relayvsr_x4"), "RelayVSR 4x model (diffusion_models), used while '4x instead of 2x' is on."),
        combo("vae_x4", vaes, _default_file(vaes, "relayvsr", "flash", "x4"), "RelayVSR Flash VAE 4x, used while '4x instead of 2x' is on."),
        io.Combo.Input("attention", options=list(ATTENTION), default="comfy kitchen attention",
                       tooltip="Attention backend for the RelayVSR model, as Model Attention Backend sets it. Comfy Kitchen is quantized INT8 attention on Nvidia/AMD; PyTorch is used when it isn't available."),
    ]


def load_relay_pair(model_name, vae_name, attention):
    """Load (or reuse) a RelayVSR model with its attention backend, and its Flash VAE.
    Only the last pair is kept, so switching 2x/4x never holds both."""
    import nodes
    import comfy.ldm.modules.attention as attention_module
    key = (model_name, vae_name, attention)
    if key not in _LOADED:
        _LOADED.clear()
        model = nodes.UNETLoader().load_unet(model_name, "default")[0]
        function = attention_module.get_attention_function(ATTENTION[attention], None)
        if function is None:
            print(f"{LOG} Attention backend '{attention}' is unavailable; using PyTorch attention.")
            function = attention_module.get_attention_function("pytorch")
        model.set_model_optimized_attention(function)
        _LOADED[key] = (model, nodes.VAELoader().load_vae(vae_name)[0])
    return _LOADED[key]


def _clear_preview():
    """Blank this node's video preview while a new run works, instead of showing
    the previous run's video for the whole job. An `executed` event with an
    empty images list replaces the node's stored output in the frontend
    (nodeOutputStore.setOutputsByLocatorId, frontend 1.59); the real one replaces
    it again when the job ends."""
    try:
        from comfy_execution.utils import get_executing_context
        from server import PromptServer
        context = get_executing_context()
        if context is None:
            return
        server = PromptServer.instance
        display = getattr(server, "last_node_id", None) or context.node_id  # execution.py sets it just before execute
        server.send_sync("executed", {"node": context.node_id, "display_node": display,
                                      "output": {"images": [], "animated": [False]}, "prompt_id": context.prompt_id},
                         server.client_id)
    except Exception:  # noqa: BLE001 - no server (tests) or an older ComfyUI: keep the old preview
        pass


def _preview(destination):
    output_root = Path(folder_paths.get_output_directory()).resolve()
    if destination.is_relative_to(output_root):
        subfolder = destination.parent.relative_to(output_root).as_posix()
        saved = ui.SavedResult(destination.name, "" if subfolder == "." else subfolder, io.FolderType.output)
    else:
        temp_root = Path(folder_paths.get_temp_directory()).resolve()
        subfolder = destination.parent.relative_to(temp_root).as_posix()
        saved = ui.SavedResult(destination.name, "" if subfolder == "." else subfolder, io.FolderType.temp)
    preview = ui.PreviewVideo([saved]).as_dict()
    preview["text"] = [str(destination)]
    return preview


class CoachBateRelayVideoPlan(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="CoachBateRelayVideoPlan", display_name="CoachBate Long Video • Input and Options", category=CATEGORY,
                         inputs=_source_and_option_inputs(),
                         outputs=[JOB.Output("job"), io.Int.Output("chunks"), io.Boolean.Output("use_x4"), io.String.Output("summary")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        # Always re-plan: every run gets its own temp workdir, so a cached job
        # would point Chunk/Assemble at a previous run's (possibly deleted) files.
        return float("nan")

    @classmethod
    def execute(cls, video_path, relay_scale, double_fps, enable_dlss, hdr, chunk_frames, context_frames, max_frames, codec,
                quality, filename_prefix, images=None, audio=None, frame_rate=0.0):
        job, summary = plan_job(video_path, relay_scale, 2 if double_fps else 1, enable_dlss, hdr, chunk_frames, context_frames,
                                max_frames, codec, quality, filename_prefix, images, audio, frame_rate)
        return io.NodeOutput(job, job["chunks"], job["scale"] == 4, summary)


class CoachBateRelayVideoChunk(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="CoachBateRelayVideoChunk", display_name="CoachBate Long Video • Process and NVENC Chunk", category=CATEGORY, inputs=[
            JOB.Input("job"), io.Int.Input("index", default=0, min=0, max=1000000),
            io.Model.Input("model", optional=True, lazy=True), io.Vae.Input("vae", optional=True, lazy=True),
            SETTINGS.Input("dlss_settings", optional=True, lazy=True),
            *_relay_tuning_inputs(),
        ], outputs=[io.String.Output("completed_job")], description="Decode one bounded chunk → optional DLSS5 → native one-step RelayVSR → optional RTX frame doubling on the upscaled frames → optional HDR → NVENC. No image tensors are returned to the graph cache.")

    @classmethod
    def check_lazy_status(cls, job, model=None, vae=None, dlss_settings=None, **kwargs):
        needed = [name for name, value in (("model", model), ("vae", vae)) if value is None]
        if job["dlss"] and dlss_settings is None:
            needed.append("dlss_settings")
        return needed

    @classmethod
    def execute(cls, job, index, seed, detail, hdr_luminance, model=None, vae=None, dlss_settings=None):
        process_chunk(job, index, model, vae, dlss_settings, seed, detail, hdr_luminance)
        return io.NodeOutput(str(Path(job["workdir"]) / "job.json"))


class CoachBateRelayVideoAssemble(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="CoachBateRelayVideoAssemble", display_name="CoachBate Long Video • Join Chunks and Restore Audio", category=CATEGORY, inputs=[
            io.String.Input("completed_job", force_input=True), io.Boolean.Input("keep_chunks", default=False),
        ], outputs=[io.String.Output("video_path")], is_output_node=True,
            description="Stream-copy the encoded chunks into one MP4. Copy compatible audio, otherwise encode audio to AAC. Never decodes the finished video into an image batch.")

    @classmethod
    def execute(cls, completed_job, keep_chunks):
        job_file = Path(completed_job).resolve()
        temp_root = Path(folder_paths.get_temp_directory()).resolve()
        if not job_file.is_relative_to(temp_root) or job_file.name != "job.json":
            raise ValueError("Expected a job manifest in ComfyUI's temp folder.")
        destination = assemble_job(json.loads(job_file.read_text(encoding="utf-8")), keep_chunks)
        return io.NodeOutput(str(destination), ui=_preview(destination))


class CoachBateRelayVideoUpscale(io.ComfyNode):
    """Drop-in upscaler for the end of a workflow: IMAGE (+ AUDIO) in, VIDEO out.
    Plan + every chunk + join in one node, with no Pixaroma loop or graph
    expansion; it loads the RelayVSR pair itself (2x or 4x by one toggle)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CoachBateRelayVideoUpscale", display_name="CoachBate RelayVSR, DLSS5, HDR Upscale (long video)", category=CATEGORY,
            inputs=[
                io.Image.Input("images", optional=True, tooltip="Frames to upscale, in order. Written losslessly to the temp folder, then processed in chunks. Leave unconnected to read video_path instead."),
                io.Audio.Input("audio", optional=True, tooltip="Audio for the images; muxed back unchanged."),
                SETTINGS.Input("dlss_settings", optional=True, lazy=True, tooltip="DLSS5 Settings. Needed when DLSS5 is on. Its upscaling factor stacks with RelayVSR (1.5x then 2x = 3x); the result is capped at 4K, downscaling the source first if needed."),
                io.Float.Input("fps", default=24.0, min=0.001, max=1000.0, step=0.001, tooltip="Frame rate of the images input. Ignored with video_path (the file's own rate is used)."),
                io.Combo.Input("chunk_frames", options=CHUNK_CHOICES, default="auto",
                               tooltip="Source frames per chunk. Bigger is faster (each chunk reprocesses its context frames and restarts frame generation, DLSS5 and the encoder); the limit is system RAM (VRAM does not grow with chunk size). With RelayVSR on, the decode streams its output to the encoder 15 frames at a time, so a chunk holds only source-size frames; with RelayVSR off every output frame of the chunk is held as float32 until it is encoded. auto: fits the chunk in 60% of the RAM free when the job starts, at most 1200. max: all free RAM but 4 GB, fastest. The summary shows the size chosen."),
                io.Int.Input("frame_multiplier", display_name="framerate multiplier", default=2, min=1, max=4,
                             tooltip="Frame generation (RTX or FILM, see frame_generator): output FPS = source FPS x this. 1 = off. Skipped when the source is above 30 FPS."),
                io.Boolean.Input("dlss5", display_name="DLSS5", default=False, tooltip="Run DLSS5 on every frame before RelayVSR (connect dlss_settings)."),
                io.Combo.Input("hdr", display_name="HDR", options=["off", "HLG", "PQ"], default="off", tooltip="RTX TrueHDR to 10-bit BT.2020 HLG or PQ (HEVC or AV1 only)."),
                io.Boolean.Input("relayvsr", display_name="RelayVSR", default=True, tooltip="One-step RelayVSR upscale. Off = frame generation / DLSS5 / HDR only, at source size (or DLSS5's upscale)."),
                io.Boolean.Input("use_4x", display_name="4x instead of 2x", default=False, tooltip="RelayVSR scale: loads model_x4 + vae_x4 instead of the x2 pair. Output = source size x 2 or x 4, at most 4K (3840x2160 either way round): a bigger result downscales the source first (lanczos)."),
                io.Int.Input("context_frames", default=15, min=0, max=90, step=15, tooltip="Previous source frames reprocessed for temporal context at each chunk seam. Rounded up to a multiple of 15."),
                io.String.Input("video_path", default="", multiline=False, tooltip="Optional: read this file instead of the images input (full path, or a file in ComfyUI's input folder). Memory then stays flat however long the video is."),
                io.Int.Input("max_frames", default=0, min=0, max=10000000, tooltip="0 = all frames. Set 60 for a quick test."),
                io.Combo.Input("codec", options=list(CODECS), default="HEVC NVENC"),
                io.Int.Input("quality", default=18, min=0, max=51, tooltip="NVENC CQ: smaller means higher quality and larger files. Save Video stream-copies this encode (format and codec auto)."),
                io.String.Input("filename_prefix", default="", tooltip="Blank with video_path: saves <source name>_RelayVSR.mp4 in ComfyUI's output folder (_2, _3... if taken). Blank with images: the video goes to the temp folder and out of the VIDEO output (wire it to Save Video). Set a prefix to save it in ComfyUI's output folder instead. %date:yyMMdd% and %NodeName.widget% are expanded."),
                *_model_inputs(),
                *_relay_tuning_inputs(),
                io.Boolean.Input("keep_chunks", default=False,
                                 tooltip="Off: the job works in ComfyUI's temp folder (temp/_relayvsr_work), which ComfyUI empties at every start, so Pause / Continue works until a restart and a crash starts over. "
                                         "On: it works in output/_relayvsr_work instead, so a crash or restart resumes from the last finished chunk, and the chunk MP4s are kept there after joining (🗑 Discard unfinished… deletes them)."),
                # New widgets go here, at the end: saved workflows store widget values by position.
                io.Combo.Input("frame_generator", options=FRAME_GENERATORS, default="RTX",
                               tooltip="RTX: NVIDIA Video Frame Generation, fast, detects shot changes. FILM: Google's FILM model through ComfyUI's core frame interpolation (as in a Run Frame Interpolation Model node), slower and usually cleaner; no shot-change detection. Used when the framerate multiplier is above 1."),
                io.Combo.Input("film_model", options=film_model_choices(), default=film_model_choices()[0],
                               tooltip="FILM model file from models/frame_interpolation (film_net_fp16.safetensors)."),
                io.Boolean.Input("frame_gen_first", display_name="frame generation before upscale", default=False,
                                 tooltip="Picking FILM in frame_generator turns this on, picking RTX turns it off (you can still change it after). "
                                         "Off: frame generation runs last, on the upscaled frames, so DLSS5 and RelayVSR only process the real frames. "
                                         "On: it runs first, on the source-size frames, then DLSS5 and RelayVSR process every frame. Much faster with FILM at a 4K output "
                                         "(FILM costs about 16x less at 1/4 the width), slower with RTX; RelayVSR then also upscales any frame generation artifacts."),
            ],
            outputs=[io.Video.Output("VIDEO"), io.String.Output("video_path"), io.String.Output("summary")],
            is_output_node=True,
            description="Upscale a clip or a long video in bounded chunks: optional DLSS5 -> one-step RelayVSR 2x/4x -> optional RTX or FILM frame generation on the upscaled frames -> optional RTX HDR -> NVENC, then stream-copy the chunks together with the audio. VIDEO out for Save Video.")

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")  # every run plans a fresh temp workdir

    @classmethod
    def check_lazy_status(cls, dlss_settings=None, dlss5=False, **kwargs):
        return ["dlss_settings"] if dlss5 and dlss_settings is None else []

    @classmethod
    def execute(cls, fps, chunk_frames, frame_multiplier, dlss5, hdr, relayvsr, use_4x, context_frames, video_path, max_frames,
                codec, quality, filename_prefix, model_x2, vae_x2, model_x4, vae_x4, attention, seed, detail, hdr_luminance,
                keep_chunks, frame_generator="RTX", film_model="", frame_gen_first=False, images=None, audio=None, dlss_settings=None):
        started = time.monotonic()
        _clear_preview()
        film = frame_generator == "FILM" and int(frame_multiplier) > 1
        if images is None and not video_path.strip():
            raise ValueError("Connect images (+ audio), or set video_path.")
        if dlss5 and dlss_settings is None:
            raise ValueError("DLSS5 is on but dlss_settings is not connected.")
        model = vae = None
        relay_scale = "4x" if use_4x else "2x"
        if relayvsr:
            model, vae = load_relay_pair(model_x4, vae_x4, attention) if use_4x else load_relay_pair(model_x2, vae_x2, attention)
            loaded = relay_scale_of(model, vae)
            if loaded != SCALES[relay_scale]:
                which = "model_x4 / vae_x4" if use_4x else "model_x2 / vae_x2"
                raise ValueError(f"{which} holds a {loaded}x RelayVSR pair; pick the {relay_scale} files there.")
        dlss_factor = float(dlss_settings.options.upscaling_factor) if dlss5 else 1.0
        _PAUSE.clear()  # a pause asked for before this run started does not apply to it
        key = work_key(images if images is not None else resolve_source(video_path), dict(
            fps=fps if images is not None else None, frame_multiplier=frame_multiplier, dlss5=dlss5,
            dlss=dlss_settings if dlss5 else None, hdr=hdr, hdr_luminance=hdr_luminance if hdr != "off" else None,
            relayvsr=relayvsr, use_4x=use_4x, context_frames=context_frames, max_frames=max_frames, codec=codec, quality=quality,
            model=(model_x4, vae_x4) if use_4x else (model_x2, vae_x2), attention=attention, seed=seed, detail=detail,
            audio=None if audio is None else tuple(audio["waveform"].shape),
            # only with FILM, so RTX jobs started before FILM existed keep their folder and resume
            **({"frame_generator": ("FILM", film_model)} if film else {}),
            # "whole video": generated once before the chunks (2026-11-29); a new value so
            # folders from the per-chunk version are never resumed into this one
            **({"frame_gen_first": "whole video"} if frame_gen_first and int(frame_multiplier) > 1 else {})))
        job, summary = plan_job(video_path, relay_scale, frame_multiplier, dlss5, hdr, chunk_frames, context_frames, max_frames,
                                codec, quality, filename_prefix, images, audio, fps, relay=relayvsr, dlss_factor=dlss_factor, key=key,
                                keep_chunks=keep_chunks, frame_generator="FILM" if film else "RTX", frame_gen_first=frame_gen_first)
        _check_relay_inputs(job, model, vae, dlss_settings)
        finished = [i for i in range(job["chunks"]) if chunk_done(job, i)]
        prepass = bool(job.get("prepass")) and len(finished) < job["chunks"]
        interp_model = load_film(film_model) if film and (job["multiplier"] > 1 or prepass) else None
        _RUNNING.set()
        try:
            with JobProgress(job, finished, prepass=prepass) as tracker:
                if prepass:
                    tracker.begin_prepass()
                    generate_whole_video(job, interp_model, tracker.prepass_progress)
                    tracker.end_prepass()
                    if film:
                        interp_model = None  # FILM is done; let ComfyUI drop it
                        model_management.soft_empty_cache()
                for index in range(job["chunks"]):
                    if index in finished:
                        print(f"{LOG} Chunk {index + 1}/{job['chunks']} already done")
                        continue
                    tracker.begin_chunk(index)
                    process_chunk(job, index, model, vae, dlss_settings, seed, detail, hdr_luminance, tracker, interp_model)
                    tracker.end_chunk()
                    if _PAUSE.is_set() and index < job["chunks"] - 1:
                        _PAUSE.clear()
                        model_management.unload_all_models()  # free the GPU while paused
                        model_management.soft_empty_cache()
                        tracker.send(f"Paused after chunk {index + 1}/{job['chunks']} · ▶ Continue resumes", force=True)
                        print(f"{LOG} Paused after chunk {index + 1}/{job['chunks']}. Queue the same workflow again to continue; "
                              f"finished chunks are kept in {job['workdir']}"
                              + ("" if keep_chunks else " until ComfyUI restarts (keep_chunks on keeps them across a restart)"))
                        raise model_management.InterruptProcessingException()
                tracker.send("joining the chunks", force=True)
                destination = assemble_job(job, keep_chunks)
                tracker.send(f"Done in {_clock(time.monotonic() - started)}", force=True)
        finally:
            _RUNNING.clear()
            _PAUSE.clear()
        summary += f"; done in {(time.monotonic() - started) / 60:.1f} min"
        print(f"{LOG} {summary}")
        return io.NodeOutput(InputImpl.VideoFromFile(str(destination)), str(destination), summary, ui=_preview(destination))
