# RelayVSR long video (`nodes_relayvsr_long_video.py`)

Runs a long video through RelayVSR in bounded chunks, so memory stays flat however
long the clip is. Two ways to wire it:

- **`CoachBateRelayVideoUpscale` — "CoachBate RelayVSR, DLSS5, HDR Upscale
  (long video)", recommended.** A drop-in for the end of any video workflow and
  the custom-node replacement for the stock "RelayVSR, DLSS5, HDR Upscale v2"
  subgraph: `images` + `audio` + `fps` in, **`VIDEO`** out (wire it to stock
  Save Video, whose auto/auto stream-copies the node's NVENC encode), plus
  `video_path` and `summary`. Plans, runs every chunk in a Python loop and joins
  them. It loads the RelayVSR pair itself: **`4x instead of 2x`** picks
  `model_x4`/`vae_x4` over `model_x2`/`vae_x2` (file widgets, defaulting to the
  first `relayvsr_x2*` / `relayvsr*flash*x2*` names), with an `attention`
  backend widget (what Model Attention Backend did). Only the selected pair is
  loaded and it stays cached across runs (`_LOADED`, one pair). Toggles:
  `RelayVSR` (off = frame generation / DLSS5 / HDR only, and DLSS5 may then
  upscale), `DLSS5` (connect `dlss_settings`), `HDR` off/HLG/PQ, `framerate
  multiplier` 1-4. `video_path` replaces the images input for long files. A
  blank `filename_prefix` (default) writes the joined MP4 to the temp folder for
  the VIDEO output; set one to save into output from the node. Example:
  `example_workflows/Long Video RelayVSR - All in One.json` (Templates menu):
  Load Video -> Get Video Components -> the node -> Save Video. No Pixaroma
  loop, no graph expansion per chunk, and ComfyUI's progress bar counts chunks.
- **The three-node version below**, inside Pixaroma's Loop Start / Loop End.
  Same code underneath (`plan_job` / `process_chunk` / `assemble_job`), kept so
  existing workflows still load.

| Node | Does |
|---|---|
| `CoachBateRelayVideoUpscale` | Everything below in one node, models loaded by the node. Outputs `VIDEO`, `video_path`, `summary`. |
| `CoachBateRelayVideoPlan` | Probes the source, sizes the output at source x 2 or x 4, writes a job manifest to a fresh temp folder. Outputs `job`, `chunks` (wire to the loop count), `use_x4` (drives a 2x/4x model switch), `summary`. |
| `CoachBateRelayVideoChunk` | Per loop index: decode one chunk plus overlap → optional RTX frame doubling → optional DLSS5 → one-step RelayVSR → optional RTX HDR → NVENC to a temp MP4. Returns only the manifest path. |
| `CoachBateRelayVideoAssemble` | After Loop End: stream-copies the chunks into one MP4, restores the source audio, verifies frame count and HDR tags, previews the result. |

No new Python packages. Needs, all optional at import time (missing ones fail
only when that feature is used, with a message naming the pack):
ComfyUI with native RelayVSR (`RelayVSRConditioning` / `VSRDecode`),
Pixaroma (loop nodes), ComfyUI_Nvidia_VFX_Nodes (frame generation, TrueHDR),
ComfyUI-DLSS5-Enhancer, and `ffmpeg`/`ffprobe` on PATH built with NVENC.

## Options

- `relay_scale` (Plan node; `4x instead of 2x` on the all-in-one node) 2x or 4x: output is exactly the source size times that (the
  source is rounded down to even first), **capped at 4K**: when source x scale
  would pass 3840x2160 (2160x3840 portrait), the source is downscaled first so
  the output fits (`MAX_OUTPUT`, `fit_source`). The downscale is ffmpeg lanczos
  with accurate rounding and full chroma, applied as each chunk is decoded from
  the original frames. A 720p source at 4x therefore runs at 960x540 -> 3840x2160;
  2x from 1080p is already 4K. The same cap applies with RelayVSR off when DLSS5
  upscales. RelayVSR ships one native model per
  scale, so `use_x4` drives the switch that loads the matching model and VAE.
  The old `target` box (2K / 4K) and `auto` scale were removed 2026-11-15: they
  pre-resized the source to target / scale, which is a resize, not a Relay
  setting.
- `max_frames=60` for a quick test, `0` for the full video.
- **Source**: `video_path`, or the optional `images` (+ `audio`, `frame_rate`)
  inputs so any node can trim / crop / resize first. Connected images win over
  `video_path`. They are written once to `source.nut` in the job's temp folder
  (FFV1 lossless video, every frame a keyframe, exact 1/fps timestamps, audio as
  FLAC) and chunked from there like a file; the file is deleted after the join.
  `frame_rate` is required with images (wire the FPS from Get Video Components
  or similar). **Images mode does not scale to long videos**: the upstream IMAGE
  batch is float32 in RAM, about `frames x width x height x 12` bytes (a
  30-minute 1080p 24 fps clip is ~1 TB). For long videos use `video_path`.
- Frame generation and DLSS5 have separate switches (`double_fps` on the Plan
  node, `framerate multiplier` 1-4 on the all-in-one). It is always skipped when
  the source is above 30 FPS. It runs last, on the upscaled frames (see "Chunk size").
- HDR: off, BT.2020 HLG, or BT.2020 PQ. Input must be SDR.
- DLSS5 runs before RelayVSR, and on the all-in-one node its upscaling factor
  stacks with RelayVSR's (`job_dimensions`): 1.5x (Quality) then 2x = 3x. The 4K
  cap applies to the product, so a 1088x1920 source with 1.5x + 2x is shrunk to
  720x1270, DLSS5 makes 1080x1906 and RelayVSR 2160x3812. RelayVSR then works on
  the bigger DLSS5 frames, so it is slower than RelayVSR alone at the same final
  size. With RelayVSR off, DLSS5's factor alone sets the size. The three-node
  Plan/Chunk version still plans DLSS5 at 1x and says so if the settings differ.
- Relay inference is fixed at **1 step, CFG 1, Euler, simple, denoise 1**.
- `chunk_frames` (default **auto**) and 15 frames of previous context, both
  multiples of Relay's 15-frame keyframe interval. See "Chunk size" below.
- Output lands in **ComfyUI output / filename_prefix** with a unique name and a
  `.job.json` sidecar. All-in-one with a blank prefix: `video_path` source ->
  `output/<source name>_RelayVSR.mp4` (`_2`, `_3`, ... if taken; never next to the
  source, a node writes only to ComfyUI's output/temp); images source -> the temp
  folder, for Save Video.
- `filename_prefix` expands `%date:yyMMdd%` (any yyyy/yy/MM/dd/hh/mm/ss
  format) on the server, same code as CoachBate Video Combine
  (`filename_tokens.py`).

## Pause, resume and crashes (all-in-one node)

Each job works in `temp/_relayvsr_work/<source name>_<hash>/`, or with
`keep_chunks` on in `output/_relayvsr_work/<source name>_<hash>/` (2026-11-20,
Marc: temp by default, the output folder only when chunks are kept). ComfyUI
empties temp at every start, so without `keep_chunks` Pause / Continue works
until a restart and a crash starts over; with it a crash or restart resumes too,
and the chunks stay there after the join. An earlier run's folder is found in
either place (`job_workdir`); turning `keep_chunks` on moves a temp one to the
output folder. The hash covers the source (path, size,
modification time; for an images source its shape and a few sampled frames) and
every setting that changes the frames or the encode (`work_key`), so queueing the
same video with the same settings again **resumes**: finished chunks are kept
(written as `.partial` and renamed when complete, frame count re-checked) and
skipped. A resumed job keeps the chunk size of its first run, even if
`chunk_frames` now says otherwise, so the chunk boundaries match.

Buttons on the node:
- **⏸ Pause after this chunk**: finishes the current chunk, unloads the models
  so the GPU is free, and ends the run as interrupted.
- **▶ Continue**: queues the workflow again, which resumes.
- **🗑 Discard unfinished…**: lists the work folders of stopped, paused or crashed
  jobs, and kept chunks, in both places (source, chunks done, size) and deletes
  them after a confirm.
ComfyUI's own Cancel also works and only loses the chunk in progress; a crash
loses the same. A finished job deletes its work folder (and `_relayvsr_work`
when empty). Routes: `POST /coachbate/relayvsr/pause`,
`GET /coachbate/relayvsr/unfinished`, `POST /coachbate/relayvsr/discard`.
The three-node Plan/Chunk/Assemble version still uses a temp workdir.

GPU-tested 2026-11-20: a 300-frame 2x x3 job paused after chunk 2 of 5 (VRAM
back to 2.6 GB), then the rerun skipped chunks 1-2 and joined 900 frames.

## Progress

A new run blanks the node's video preview as it starts (`_clear_preview` sends an
`executed` event with no images, which replaces the stored output in the
frontend), so the previous run's video doesn't sit there for the whole job.

The all-in-one node shows one bar for the whole job (`JobProgress`), not one per
chunk, plus a status line on the node: `Chunk 2/5 · upscaling + encoding · 34%`
and `0:23 elapsed · ~0:44 left · ~1:07 total`. Each chunk's stages (reading,
DLSS5, RelayVSR, upscaling + encoding) are weighted by their share of the chunk's
time, starting from measured defaults and re-measured after every chunk, so the
bar moves at an even pace. While the job runs, the inner ComfyUI progress bars
(the RelayVSR sampler's blocks, DLSS5's frames) report into their stage instead
of replacing the node's bar; the bar never moves backwards. Chunks finished by an
earlier run count as done but not toward the speed. Checked 2026-11-20 on a 64 s
job: the estimated total was 74 s at 13 s and 61-68 s from then on.

## Seams and timing

Each chunk decodes its previous context plus one next-frame endpoint; the
overlap is discarded before encoding. RTX frame generation emits `(N-1)*m+1`
frames for multiplier m, so only the very last chunk holds its final frame m-1
extra ticks to keep the duration exactly N/FPS. Manual `shot_change` is off; automatic shot-change
detection is on. Chunks are processed independently with overlap, not as one
continuous model state, so subtle changes at chunk boundaries are possible,
especially with strong enhancement.

Fractional FPS is carried as a rational. VFR sources are normalised to their
average FPS. Seeks keep global timestamps with a 2 s preroll so chunk boundaries
pick the same CFR frames as a continuous decode. Audio is added once at the end:
copied when compatible (AAC/MP3/AC3/EAC3/ALAC), otherwise encoded to AAC.

## Long videos (30 minutes and up)

With `video_path`, length is not a memory problem: each chunk is decoded from the
file, processed and encoded to a temp MP4, and only the chunk files grow (on
disk, in ComfyUI's temp folder). The Plan step reads only the last few seconds to
count frames, and the join is a stream copy. Use the all-in-one node for long
runs: the three-node version clones the loop body once per chunk through graph
expansion (a 30-minute 24 fps clip at 300-frame chunks is 144 rounds), which
works (Pixaroma allows 100,000) but carries bookkeeping the Python loop avoids.

## Chunk size (auto / max) and memory

Bigger chunks are faster: each chunk reprocesses its context frames (15 of 60 is
25% extra work, 15 of 1200 about 1%) and restarts frame generation, DLSS5 and the
encoder. Measured 2026-11-20 on the 5090 through the all-in-one node, 600 source
frames of 864x480 -> 1728x960 with frame doubling and DLSS5, ~17 GB RAM free:

| chunk_frames | chosen | time | server RSS rise |
|---|---|---|---|
| 60 | 10 x 60 | 243 s | +3.6 GB |
| auto | 4 x 165 | 187 s | +8.5 GB |
| max | 3 x 225 | 178 s | +11.3 GB |

After the streamed decode, GPU YUV conversion and frame generation last (same day),
a 25 s 1088x1920 portrait clip at 2x (-> 2160x3808, the 4K cap) with frame
generation x3, DLSS5 off, AV1: **170 s for the whole clip**, 2 chunks of 405 (max,
28 GB free), 1,800 frames out. The old code took ~205 s per 120-frame chunk of the
same clip (DLSS5 on, 62 s of it), about 4x slower without DLSS5. Roughly 7 minutes
per minute of 24 fps video at these settings.

Then, from a cProfile of one chunk (set `COACHBATE_RELAYVSR_PROFILE` to a folder
before starting ComfyUI and every chunk writes `chunk_NNNN.prof` there):
- **Decoded frames stay on the GPU** (`_decode_on_device`): `VAE.decode` always
  writes its output to CPU memory, and frame generation copied every 4K frame
  (~100 MB float32) straight back; ~12 s of a 150-frame chunk was transfers.
- **The CPU copy of the encoded bytes happens on the feeder thread** (own CUDA
  stream, pinned buffer), so the main thread goes straight on to the next decode.
  HDR samples are packed to 16 bits on the GPU first.
- **RTX TrueHDR is loaded once per chunk** (`_true_hdr`): the TrueHDR node loads
  the effect on every call (~2 s) and was called every 4 frames. 30 frames of 4K
  HLG: 55 s -> 8 s, bit-identical output.
Same clip, whole: **114 s** (from 170 s), with only 15 GB free (4 chunks of 165),
GPU 61% busy on average. About 4.5 minutes per minute of 24 fps video at these
settings. What's left on the GPU side is mostly the Flash decode's own kernels
(`window_attention`, int8 linear in comfy_kitchen), which block the host per call.

The RAM estimate came out ~15% above the measured rise (that is the `RAM_MARGIN`
slack), and VRAM stayed within ~4 GB of idle at every size. Also GPU-checked the
same day, all with exact frame counts, audio and tags: RelayVSR 2x and 4x with the
node loading the pair itself, 4x + doubling + DLSS5 (auto picked 30 at 186 MB per
frame), frame generation x3 / x4 with RelayVSR off, and 2x HLG (10-bit, BT.2020,
arib-std-b67).

**System RAM is the limit, not VRAM.** Frame generation, DLSS5 and the RelayVSR
Flash decode all run one frame at a time on the GPU and write into CPU tensors;
the diffusion step runs keyframes in fixed token chunks. So VRAM depends on
resolution, not chunk length.

**The decode is streamed** (2026-11-20, `decode_plan` / `decode_stream`). The
Flash decoder works in 15-frame windows between keyframes, each starting from an
empty history and conditioned only on the keyframe latents on either side, so a
chunk is decoded a few windows per `vae.decode` call and each group goes straight
to the encoder (a group after the first drops its leading keyframe, which the
previous group already output). The output is bit-identical to a whole-chunk
decode (`tests/test_relayvsr_long_video.py` checks it on a small real Flash
decoder), and windows that hold only context frames are not decoded at all.
Before this, every output frame of the chunk sat in RAM as float32 until the
encode (and the VSR Decode node's `reshape(-1, ...)` copied it once more): at 4x
with frame doubling ~430 MB per source frame, so `max` picked 30-frame chunks for
a 27-second 720p clip with ~20 GB free (20 chunks).

Now a chunk holds only source-size frames: the decoded source, the
frame-generation batch and the DLSS5 batch the decode reads, about
`(2 x multiplier + 1) x source pixels x 12 bytes` per source frame, plus one
fixed decode group (`decode_group_windows`: as many windows as fit 1.5 GB of
output, 1-8; a 4K window is ~1.6 GB). Same 27-second clip: 2 chunks. With
RelayVSR off nothing is decoded, DLSS5 writes every output frame, and the old
`multiplier x (output + source) x 12 bytes` estimate still applies.

**Frame generation runs last** (2026-11-20, Marc: "that is how i always did it
in the past"): read -> DLSS5 -> RelayVSR -> frame generation on the upscaled
frames -> HDR -> NVENC. RelayVSR and DLSS5 only process the real frames (with x3
generation they used to process three times as many), and frame generation adds
nothing to chunk RAM: `generate_frames` drives NVIDIA's `nvvfx` effect directly,
loaded once per chunk, fed each decoded frame as it streams out, and its frames
stay on the GPU for the YUV conversion. (The RTX Video Frame Generation node
loads an effect per call and writes its whole output batch to CPU RAM, several GB
per 4K decode group.) Each chunk upscales its own frames plus the next one so the
gap after its last frame is generated (`chunk_window`).

**FILM instead of RTX** (`frame_generator`, 2026-11-20, Marc finds it better
quality): `film_frames` runs ComfyUI's core FILM model (`film_model` from
`models/frame_interpolation`, loaded once per job by the core Load Frame
Interpolation Model code) with the same calls as the Run Frame Interpolation
Model node, which is what Marc's "FILM Interpolation" subgraph uses: flow once
per pair for every timestep, features reused between pairs. Same streaming
contract as `generate_frames` (frames stay on the GPU, `(N-1)*m+1` per chunk).
FILM is much slower than RTX and has no shot-change detection. The setting goes
into `work_key` only when FILM is picked, so RTX jobs keep their old folders.
`film_frames` feeds FILM the same tensor layout as the node
(`frame[None].movedim(-1, 1)`): a contiguous layout picked other conv kernels and
drifted by ~1e-3; with the node's layout the output is bit-identical (unit test).

**Frame generation before upscale** (`frame_gen_first`, 2026-11-21): off by
default. On, the order is read -> frame generation at source size -> DLSS5 ->
RelayVSR -> HDR -> NVENC (`generate_first`). Why: FILM at a 4K output cost ~1 s a
frame pair and nearly all 32 GB of VRAM (813 frames 952x540 -> 3808x2160 x3 took
~17 s per 15 source frames, the decode only 1.4 s of that); at source size FILM is
~16x cheaper, while RelayVSR and DLSS5 then process m times the frames.

**Since 2026-11-29 frame generation first runs once over the whole video**
(`generate_whole_video`), before any chunk: source -> FILM / RTX at source size ->
`<workdir>/generated.nut` (FFV1 + NUT, 8-bit, (N - 1) x m + 1 frames at m x FPS).
The job then describes that file (`frames`, `fps`, `multiplier` 1, `hold_last` m -
1, `prepass` = the original source, `audio_source` = where the audio is), and the
chunks upscale it like any video; the last chunk holds its final frame m - 1 ticks
(`chunk_window`). The first version generated inside every chunk, context frames
included, and counted the generated frames in chunk RAM: a 15 s 1344x768 clip with
8 GB free went to 25 chunks of 15 frames, each running FILM, RelayVSR and the
decode over 15 more context frames (Marc: "not efficient at all", 560 s for the
whole workflow). Now a chunk holds only its own frames, and nothing is generated
twice. `generated.nut` is reused by a resumed job (frame count checked) and
deleted at the join with the other temp files (`temp_files`). The progress bar
gives the pass the first `PREPASS_SHARE` of the bar (FILM 30%, RTX 5%). The
`work_key` value is `"whole video"`, so folders of the per-chunk version are never
resumed, and a plan that can't reuse its folder deletes the old chunk files first.
Chunk RAM also stopped counting a second batch without DLSS5 (RelayVSR
conditioning only copies its keyframes, 1 in 15), which doubles the chunk size
there. CPU-tested end to end (`test_frame_generation_first_runs_once_over_the_whole_video`);
not yet GPU-tested in this form.

GPU-tested 2026-11-21 on the Car FPV clip (1088x1920 24 FPS, x3, AV1, output
2160x3808 72 FPS), frame generation last vs first:

| | last | first |
|---|---|---|
| FILM, RelayVSR 4x (540x952 source), 96 frames | 112 s, 31.1 GB VRAM | **44 s**, 16.8 GB |
| FILM, RelayVSR 2x (1080x1904 source), 120 frames | 138 s | **86 s** (2 chunks) |
| RTX, RelayVSR 4x, 96 frames | **16 s** | 36 s |

So: FILM first wins, most at 4x; RTX should stay last. Since then picking FILM in
`frame_generator` turns `frame_gen_first` on and picking RTX turns it off (the
node's JS, on a user change only; a loaded workflow keeps its saved value; the
schema default stays off because the default generator is RTX). All outputs had the exact
frame count (frames x 3); FILM first vs last were ~44 dB PSNR apart, and the
2-chunk run showed no jump or duplicate at its seam (output frame 315). The run
also confirmed the work folder lands in temp with keep_chunks off and that the
empty `executed` event (preview clear) arrives as the node starts.

`chunk_frames` (`resolve_chunk_frames`, decided when the job is planned, from
`psutil.virtual_memory().available`):
- **auto**: the biggest multiple of 15 whose chunk + context + endpoint fits in
  60% of the RAM free now, capped at 1200.
- **max**: all free RAM but 4 GB, no cap — fastest.
- a number: that many (rounded up to 15).
Never more than the video. With too little RAM it falls back to 15 and says so
("expect paging"). The summary prints the size and the numbers it used. Windows
can page past free RAM (a fixed size above what auto picks may still finish,
slower).
Pixaroma still keeps per-iteration graph bookkeeping, so extremely long jobs carry
some overhead even though no image tensors accumulate.

## Encoding

Frames are converted to YUV 4:2:0 on the GPU (`rgb_to_yuv420`: BT.709 8-bit
yuv420p, or BT.2020 10-bit p010le for HDR, limited range, MPEG-2 chroma siting)
and ffmpeg gets ready-made yuv420p/p010le with no scale filter. swscale's
single-threaded RGB->YUV at 4K was most of a chunk's encode time (~85 s of 205 s
for 360 frames of 2160x3808, 2026-11-20). Against swscale on real frames: SDR luma
within 1 level, chroma within 4 (filter taps); HDR luma within 4/1023 because
swscale scales the 8-bit coefficients (16 + 219y) x 1023/255 where this uses the
standard 64 + 876y. Only the bytes come back to the CPU; a thread feeds them to ffmpeg, so the next decode group runs while
the encoder works. Until 2026-11-20 each 4K float32 frame was converted on the CPU,
one at a time, after the whole decode: the GPU sat idle (~3%) for most of a chunk
with no log output. Each chunk now logs its stage times
(`Saved chunk_... in 64.8s (read, frame gen, DLSS5, RelayVSR, decode+encode)`).

HEVC NVENC by default (preset p4, CQ 18); AV1 NVENC too; H264 NVENC is SDR only.
No silent CPU-encoder fallback. Decode, scaling, colour conversion, pipes and audio
muxing still use the CPU. SDR output is tagged BT.709. HDR keeps more than 8-bit
precision into the encoder and writes 10-bit YUV420 with BT.2020 and HLG/PQ tags,
checked after the join. The join is `-c:v copy` (no second encode). On success
the job's temp files are removed unless `keep_chunks` is on; failed jobs leave
them in ComfyUI's temp folder, which ComfyUI clears at startup.

## Documentation checked (2026-11-08)

- [ComfyUI native RelayVSR](https://github.com/Comfy-Org/ComfyUI/pull/17511):
  every 15th frame is a keyframe, causal history of four keyframes, Flash decoder,
  native 2x/4x.
- [RelayVSR upstream](https://github.com/kopperx/RelayVSR) and
  [LightX2V RelayVSR](https://github.com/ModelTC/LightX2V/blob/main/scripts/relayvsr/README.md):
  separate paired 2x and 4x weights.
- None of these publish a maximum input width, height or duration; the native
  implementation pads patches and windows attention.
- [DLSS5 Enhancer](https://github.com/Blueforcer/ComfyUI-DLSS5-Enhancer): max
  output long edge 7680, short edge 4320.
- [NVIDIA VFX nodes](https://github.com/Comfy-Org/ComfyUI_Nvidia_VFX_Nodes),
  [frame generation](https://docs.nvidia.com/maxine/vfx/latest/Filters/VideoFrameGeneration.html),
  [TrueHDR](https://docs.nvidia.com/maxine/vfx/latest/Filters/TrueHDR.html): no
  published numeric resolution limit for these two filters.

## History

Written by Codex as a standalone pack (`ComfyUI-RelayVSR-LongVideo`) and
GPU-tested there (3 loop iterations, 24→48 FPS, 60 FPS bypass, both Relay scales,
2K and 4K, HEVC/AV1, HLG/PQ tags, audio, exact frame counts, CFR/VFR seams).
Moved into CoachBate 2026-11-08 with these changes: CoachBate-prefixed node keys,
lazy imports of every optional dependency, keyword (not positional) calls into the
VFX/DLSS5/RelayVSR nodes, SDR tagged BT.709 instead of sRGB, and the temp workdir
removed after a successful join.

## Stock-node alternative

`tools/build_relayvsr_stock_workflow.py` builds the same pipeline from existing
nodes only (see CLAUDE.md, "Stock-node version"). Every NVIDIA / DLSS5 /
KSampler / encoder setting is a normal node inside the "RelayVSR chunk"
subgraph; any frame multiplier works; IMAGE trim/crop nodes go right after the
loader. It needs the formats in `vhs_video_formats/` (registered by this pack)
for NVENC with a CQ widget and for tagged 10-bit HDR. Trade-off: source frames
stay in RAM for the whole run, where these custom nodes decode per chunk.
