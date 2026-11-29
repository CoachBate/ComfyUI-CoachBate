"""Run with the embedded interpreter from the ComfyUI root:
    python_embeded/python.exe ComfyUI/custom_nodes/ComfyUI-CoachBate/tests/test_relayvsr_long_video.py
(the ComfyUI directory must be importable: folder_paths, comfy, comfy_api)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
sys.path.insert(0, PACK)
sys.path.insert(0, os.path.abspath(os.path.join(PACK, "..", "..")))  # ComfyUI root

import nodes_relayvsr_long_video as r  # noqa: E402
from datetime import datetime  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402
from filename_tokens import expand_date_tokens  # noqa: E402


def test_dimensions_are_source_times_scale():
    assert r.dimensions(1280, 720, "2x") == (1280, 720, 2560, 1440, 2)
    assert r.dimensions(640, 360, "4x") == (640, 360, 2560, 1440, 4)


def test_dimensions_round_odd_sources_down_to_even():
    for w, h in [(1000, 563), (853, 480), (1919, 1081)]:
        for scale in r.SCALES:
            dims = r.dimensions(w, h, scale)
            assert all(v % 2 == 0 for v in dims[:4]), (w, h, scale, dims)
            assert max(dims[2:4]) <= 3840 and min(dims[2:4]) <= 2160, (w, h, scale, dims)
            if w * r.SCALES[scale] <= 3840 and h * r.SCALES[scale] <= 2160:
                assert dims[0] in (w, w - 1) and dims[1] in (h, h - 1)


def _job(frames, chunk=30, context=15, multiplier=2):
    return dict(frames=frames, chunk_frames=chunk, context_frames=context, multiplier=multiplier,
                chunks=-(-frames // chunk))


def test_chunks_tile_the_video_exactly():
    for multiplier in (1, 2):
        job = _job(100, multiplier=multiplier)
        covered = []
        for i in range(job["chunks"]):
            start, end, read_start, read_end = r.segment_bounds(job, i)
            covered.extend(range(start, end))
            assert read_start <= start and end <= read_end <= job["frames"]
        assert covered == list(range(100))


def test_chunk_window_with_frame_generation_last():
    # Frame generation runs on the upscaled frames: N frames -> (N-1)*m+1. Each
    # chunk upscales its own frames plus the next one (the endpoint) so the gap
    # after its last frame is generated too; the very last chunk has no endpoint,
    # is m-1 short, and holds its final frame that many ticks.
    for m in (1, 2, 3, 4):
        job = _job(100, multiplier=m)
        total = 0
        for i in range(job["chunks"]):
            start, end, read_start, read_end = r.segment_bounds(job, i)
            offset, upscale, count, repeat_last = r.chunk_window(job, i)
            assert offset == start - read_start and offset + upscale <= read_end - read_start, (m, i)
            generated = (upscale - 1) * m + 1 if m > 1 else upscale
            assert count == (end - start) * m and generated >= count - repeat_last, (m, i)
            last = i == job["chunks"] - 1
            assert repeat_last == (m - 1 if last else 0), (m, i, repeat_last)
            total += count
        assert total == 100 * m


def test_date_tokens_expand_like_the_frontend():
    now = datetime(2026, 11, 8, 7, 5, 9)
    assert expand_date_tokens(r"%date:yyMMdd%\myvideo", now) == r"261108\myvideo"
    assert expand_date_tokens("%date:yyyy-MM-dd%/%date:hhmmss%_x", now) == "2026-11-08/070509_x"
    assert expand_date_tokens("%date:yyyy-M-d h.m.s%", now) == "2026-11-8 7.5.9"
    assert expand_date_tokens("plain/%other%", now) == "plain/%other%"


GB = 2**30


def test_fixed_chunk_sizes_round_to_15_and_cap_at_the_video():
    assert r.resolve_chunk_frames("300", 10000, 15, 1, 0) == (300, "")
    assert r.resolve_chunk_frames(310, 10000, 15, 1, 0)[0] == 315  # legacy int value
    assert r.resolve_chunk_frames("1200", 100, 15, 1, 0)[0] == 105  # never past the video
    assert all(c in ("auto", "max") or int(c) % 15 == 0 for c in r.CHUNK_CHOICES)


def test_auto_and_max_fit_the_chunk_and_its_context_in_free_ram():
    per = r.chunk_bytes_per_frame(1920, 1080, 3840, 2160)  # 1080p -> 4K, RelayVSR off
    assert 130 * 2**20 < per < 160 * 2**20  # (4K + 1080p) float RGB, +15%
    for choice, budget in (("auto", 40 * GB * r.AUTO_RAM_SHARE), ("max", 40 * GB - r.MAX_RAM_RESERVE)):
        chunk, note = r.resolve_chunk_frames(choice, 100000, 15, per, 40 * GB)
        assert chunk % 15 == 0 and (chunk + 15 + 1) * per <= budget < (chunk + 15 + 15 + 1) * per, (choice, chunk)
        assert note.startswith(choice)
    assert r.resolve_chunk_frames("max", 100000, 15, per, 40 * GB)[0] > r.resolve_chunk_frames("auto", 100000, 15, per, 40 * GB)[0]


def test_auto_stops_at_its_cap_and_max_does_not():
    small = r.chunk_bytes_per_frame(640, 360, 1280, 720)
    assert r.resolve_chunk_frames("auto", 100000, 15, small, 60 * GB)[0] == r.AUTO_CHUNK_CAP
    assert r.resolve_chunk_frames("max", 100000, 15, small, 60 * GB)[0] > r.AUTO_CHUNK_CAP
    assert r.resolve_chunk_frames("max", 500, 15, small, 60 * GB)[0] == 510  # whole video in one chunk


def test_too_little_ram_still_returns_a_chunk_and_says_so():
    chunk, note = r.resolve_chunk_frames("auto", 100000, 15, r.chunk_bytes_per_frame(3840, 2160, 15360, 8640), 8 * GB)
    assert chunk == 15 and "not enough free RAM" in note



def _tiny_flash():
    import torch
    from comfy.ldm.wan.model_vsr import RelayFlash
    torch.manual_seed(0)
    flash = RelayFlash(2, latent_channels=4, dim=128, depth=2, num_heads=2, kv_groups=1, hidden_dim=128, head_dim=64)
    with torch.no_grad():
        for p in flash.parameters():
            p.copy_(torch.randn_like(p) * 0.05)
    return flash.eval()


class _FlashVAE:
    """VAE.decode's contract for the Flash decoder: frames last, [b, f, h, w, c]."""
    def __init__(self, flash):
        self.flash, self.calls = flash, 0

    def decode(self, latent, vae_options):
        self.calls += 1
        return self.flash.decode(latent, **vae_options).movedim(1, -1)


def test_streamed_decode_matches_a_whole_chunk_decode_exactly():
    import torch
    from comfy.ldm.wan.model_vsr import relay_keyframes, relay_latent_size
    flash = _tiny_flash()
    frames, h, w = 47, 48, 64  # keyframes 0, 15, 30, 45, 46: the last window is one frame
    lq = torch.rand(frames, h, w, 3)
    latent = torch.randn(1, 4, len(relay_keyframes(frames)), *relay_latent_size(h, w, flash.latent_stride))
    with torch.no_grad():
        whole = _FlashVAE(flash).decode(latent, {"lq_images": lq, "detail": 1.0})[0]
        for windows in (1, 2, 3):
            for offset, count in ((0, 47), (15, 32), (16, 20), (30, 17), (45, 2), (0, 1)):
                vae = _FlashVAE(flash)
                got = torch.cat(list(r.decode_stream(vae, latent, lq, 1.0, offset, count, windows)))
                assert torch.equal(got, whole[offset:offset + count]), (windows, offset, count)
        # windows that only hold context frames are never decoded: frames 31-46
        # need windows 30-45 and 45-46, not 0-15 or 15-30
        vae = _FlashVAE(flash)
        list(r.decode_stream(vae, latent, lq, 1.0, 31, 16, 1))
        assert vae.calls == 2


def test_streamed_chunk_ram_is_source_sized():
    out_w, out_h = 3840, 2160
    streamed = r.chunk_bytes_per_frame(960, 540, out_w, out_h, streamed=True)
    held = r.chunk_bytes_per_frame(960, 540, out_w, out_h)
    assert streamed * 6 < held  # 4x: output frames no longer accumulate
    windows = r.decode_group_windows(out_w, out_h)
    assert windows == 1 and r.decode_group_bytes(out_w, out_h, windows) < 2 * 2**30
    assert r.decode_group_windows(1728, 960) > 1
    chunk, _ = r.resolve_chunk_frames("max", 648, 15, streamed, 20 * 2**30, fixed=r.decode_group_bytes(out_w, out_h, windows))
    assert chunk == 660  # a 27 s 720p clip at 4x: one chunk with 20 GB free (was 20 chunks)


def test_output_is_capped_at_4k_by_downscaling_the_source():
    assert r.dimensions(1280, 720, "4x") == (960, 540, 3840, 2160, 4)
    assert r.dimensions(720, 1280, "4x") == (540, 960, 2160, 3840, 4)
    assert r.dimensions(1920, 1080, "2x") == (1920, 1080, 3840, 2160, 2)
    assert r.dimensions(2560, 1440, "2x") == (1920, 1080, 3840, 2160, 2)
    assert r.dimensions(1000, 1000, "4x") == (540, 540, 2160, 2160, 4)
    assert r.fit_source(1920, 1080, 4.0) == (960, 540)  # DLSS5 upscaling with RelayVSR off


def test_job_progress_covers_the_whole_job_in_order():
    job = dict(_job(100, chunk=30, multiplier=3), dlss=True, relay=True)
    p = r.JobProgress(job, skipped=[0])  # chunk 1 finished in an earlier run
    assert p.stages == ["read", "dlss", "relay", "out"]
    assert abs(p.fraction() - 0.30) < 1e-9  # resumed chunks count as done
    seen = [p.fraction()]
    for index in (1, 2, 3):
        p.begin_chunk(index)
        for stage in p.stages:
            p.begin(stage)
            for step in (0.25, 0.5, 1.0, 0.5):  # a late, smaller report never moves it back
                p.advance(step)
                seen.append(p.fraction())
        p.end_chunk()
        seen.append(p.fraction())
        assert abs(p.fraction() - sum(p.own[:index + 1]) / 100) < 1e-9
    assert all(b >= a - 1e-9 for a, b in zip(seen, seen[1:])) and p.fraction() == 1.0
    p2 = r.JobProgress(job)
    p2.begin_chunk(0); p2.begin("relay"); p2.advance(0.5)
    text = p2.text()
    assert text.startswith("Chunk 1/4 · RelayVSR · ") and "elapsed" in text
    assert r._clock(65) == "1:05" and r._clock(3725) == "1:02:05"


def test_dlss5_upscale_stacks_with_relayvsr_under_the_4k_cap():
    # 720p, DLSS5 1.5x -> 1080p, RelayVSR 2x -> 4K: the source fits as is
    assert r.job_dimensions(1280, 720, "2x", True, 1.5) == (1280, 720, 1920, 1080, 3840, 2160, 2)
    # 1080p would go to 6K: the source is downscaled so DLSS5 x RelayVSR lands on 4K
    assert r.job_dimensions(1920, 1080, "2x", True, 1.5) == (1280, 720, 1920, 1080, 3840, 2160, 2)
    # portrait, DLSS5 3x then RelayVSR 4x
    in_w, in_h, mid_w, mid_h, out_w, out_h, scale = r.job_dimensions(1088, 1920, "4x", True, 3.0)
    assert (out_w, out_h) == (mid_w * 4, mid_h * 4) and max(out_w, out_h) <= 3840 and min(out_w, out_h) <= 2160
    # every DLSS5 factor x scale x odd sizes: even, inside the cap, DLSS5's rounding
    for factor in (1.0, 1.5, 1.724, 2.0, 3.0):
        for scale in ("2x", "4x"):
            for w, h in ((853, 480), (1919, 1081), (720, 1280), (3840, 2160)):
                in_w, in_h, mid_w, mid_h, out_w, out_h, _ = r.job_dimensions(w, h, scale, True, factor)
                assert all(v % 2 == 0 for v in (in_w, in_h, mid_w, mid_h, out_w, out_h)), (factor, scale, w, h)
                assert max(out_w, out_h) <= 3840 and min(out_w, out_h) <= 2160, (factor, scale, w, h, out_w, out_h)
                assert (mid_w, mid_h) == (r._even(in_w * factor), r._even(in_h * factor))
    # RelayVSR off: DLSS5 alone sets the size
    assert r.job_dimensions(1280, 720, "2x", False, 1.5) == (1280, 720, 1920, 1080, 1920, 1080, 1)


def test_film_stream_matches_the_core_frame_interpolate_node():
    # film_frames must give exactly what ComfyUI's Run Frame Interpolation Model
    # node gives for the same batch (a real FILMNet, random weights, on the CPU),
    # however the frames arrive in groups, and stop at `keep`.
    import torch
    import comfy.model_patcher
    from comfy_extras.frame_interpolation_models.film_net import FILMNet
    from comfy_extras.nodes_frame_interpolation import FrameInterpolate
    torch.manual_seed(0)
    net = FILMNet().eval()
    with torch.no_grad():  # comfy ops skip weight init: the weights start as uninitialised memory (NaN at times)
        for p in net.parameters():
            p.normal_(0.0, 0.05)
    patcher = comfy.model_patcher.CoreModelPatcher(net, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    images = torch.rand(5, 70, 94, 3)  # sizes that are not powers of two
    for m in (2, 3):
        whole = FrameInterpolate.execute(interp_model=patcher, images=images, multiplier=m).result[0]
        assert whole.shape[0] == (5 - 1) * m + 1
        groups = [images[0:2], images[2:3], images[3:5]]
        streamed = torch.cat(list(r.film_frames(iter(groups), m, 10 ** 6, patcher)))
        assert streamed.shape == whole.shape, (m, streamed.shape, whole.shape)
        assert torch.allclose(streamed, whole.float(), atol=1e-5), (m, (streamed - whole).abs().max())
        short = torch.cat(list(r.film_frames(iter(groups), m, 6, patcher)))
        assert torch.equal(short, streamed[:6])


def test_frame_generation_first_runs_once_over_the_whole_video():
    # Frame generation before the upscale: one pass over the whole video writes
    # generated.nut ((N - 1) x m + 1 frames at m x FPS); the chunks then read it
    # like any video and the last one holds its final frame m - 1 ticks, so the
    # output is N x m frames. Real plan_job (images input), real ffmpeg FFV1 files,
    # a stand-in linear generator for FILM / RTX; every chunk read back.
    import tempfile
    import torch
    import folder_paths
    real, saved = r.frame_generator, folder_paths.get_temp_directory()

    def lerp(job, interp_model=None):
        def run(groups, keep):
            m, previous, emitted = job["multiplier"], None, 0
            for group in groups:
                for image in group:
                    frames = [previous + (image - previous) * k / m for k in range(1, m)] if previous is not None else []
                    batch = torch.stack(frames + [image])[:keep - emitted]
                    emitted += len(batch)
                    previous = image
                    yield batch
                    if emitted >= keep:
                        return
        return run

    r.frame_generator = lerp
    try:
        with tempfile.TemporaryDirectory() as base:
            folder_paths.set_temp_directory(base)
            torch.manual_seed(0)
            n = 20
            source = (torch.rand(n, 36, 64, 3) * 255).round() / 255
            for m, chunk in ((2, "15"), (3, "30")):
                job, summary = r.plan_job("", "2x", m, False, "off", chunk, 15, 0, "HEVC NVENC", 18, "", images=source,
                                          frame_rate=24.0, relay=True, key=f"t{m}", frame_gen_first=True)
                total = (n - 1) * m + 1
                assert job["frames"] == total and job["multiplier"] == 1 and job["hold_last"] == m - 1
                assert Fraction(job["fps"]) == 24 * m and "once over the whole video" in summary
                r.generate_whole_video(job)
                assert r.frame_count(job["source"]) == total
                expected = torch.cat(list(lerp(dict(job, multiplier=m))([source], total)))
                expected = (expected * 255).round() / 255  # 8-bit, as written
                out, counts = [], 0
                for i in range(job["chunks"]):
                    offset, upscale, count, repeat_last = r.chunk_window(job, i)
                    frames = r.read_chunk(job, i)[offset:offset + upscale]
                    assert len(frames) == count - repeat_last, (m, i)
                    out.append(frames)
                    counts += count
                    if i < job["chunks"] - 1:
                        assert repeat_last == 0
                assert repeat_last == m - 1 and counts == n * m  # the output: N x m frames
                got = torch.cat(out)
                assert got.shape == expected.shape and (got - expected).abs().max() < 0.6 / 255, (m, (got - expected).abs().max())
                # a second run reuses the generated file
                mtime = Path(job["source"]).stat().st_mtime_ns
                r.generate_whole_video(job)
                assert Path(job["source"]).stat().st_mtime_ns == mtime
    finally:
        r.frame_generator = real
        folder_paths.set_temp_directory(saved)


def test_chunk_ram_counts_a_dlss5_batch_only_with_dlss5():
    # RelayVSR conditioning copies only every 15th frame, so without DLSS5 a
    # chunk holds one source batch, not two (that halved the chunk size)
    with_dlss = r.chunk_bytes_per_frame(1344, 768, 2688, 1536, streamed=True, dlss=True)
    without = r.chunk_bytes_per_frame(1344, 768, 2688, 1536, streamed=True, dlss=False)
    assert abs(without / with_dlss - (1 + 1 / 15) / 2) < 1e-3


def test_work_folder_is_temp_unless_chunks_are_kept():
    import tempfile
    import folder_paths
    saved = folder_paths.get_output_directory(), folder_paths.get_temp_directory()
    with tempfile.TemporaryDirectory() as base:
        folder_paths.set_output_directory(os.path.join(base, "out"))
        folder_paths.set_temp_directory(os.path.join(base, "temp"))
        try:
            temp_dir = r.job_workdir("clip_abc", keep=False)
            assert temp_dir == r.work_root(False) / "clip_abc" and "temp" in temp_dir.parts
            assert r.job_workdir("clip_abc", keep=True) == r.work_root(True) / "clip_abc"
            # an earlier temp run: keep off resumes it in place, keep on moves it to output
            temp_dir.mkdir(parents=True)
            (temp_dir / "job.json").write_text('{"chunks": 2}')
            (temp_dir / "chunk_0000000.mp4").write_bytes(b"x")
            assert r.job_workdir("clip_abc", keep=False) == temp_dir
            kept = r.job_workdir("clip_abc", keep=True)
            assert kept == r.work_root(True) / "clip_abc" and (kept / "chunk_0000000.mp4").is_file() and not temp_dir.exists()
            # and an output folder is still found with keep off
            assert r.job_workdir("clip_abc", keep=False) == kept
            jobs = r.unfinished_jobs()
            assert [(j["name"], j["done"], j["kept"]) for j in jobs] == [("clip_abc", 1, True)]
            assert r.discard_jobs(["clip_abc", "../out"]) == ["clip_abc"] and not kept.exists()
        finally:
            folder_paths.set_output_directory(saved[0])
            folder_paths.set_temp_directory(saved[1])

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} passed")
