# Vulkan stroke board

Run from the checkout root on Linux with Python 3.10 or newer, the Linux GPUI
build dependencies and a Vulkan GPU with timestamp queries. Keep the machine
free of other benchmarks, tests and builds. Select one adapter on multi-GPU
machines. For example, on Mesa, set `DRI_PRIME=pci-0000_03_00_0!` for the GPU
at PCI address 0000:03:00.0. The runner records the selected adapter and rejects
software adapters, missing GPU timestamps and missing stroke meshes.

```sh
set -e
script/stroke-board build
for phase in grid cold mixed pipeline mixed-pipeline timestamps tiles quads uncached; do
    timeout 300 script/stroke-board "$phase"
done
```

The build step needs the main baseline commit
`cdd4e3f8a47e338e8a0f0142f8072668e9612cc6` locally. It extracts the commit into
a temporary directory and copies the fixture, manifest, lockfile and benchmark
profiling helpers. It uses the tile constructor there and removes references
to the newer stroke APIs. Cargo builds separate release artifacts with
`bench-support` and checks the dependency trees for `test-support`. Use a clean
checkout for a reproducible candidate. A phase overwrites its own files in
`target/strokes`. Save those files before comparing another revision.

Construction measures the headless renderer, including driver loading.
Main loads both Vulkan and GL here. The Linux candidate can skip EGL when
Vulkan provides the preferred GPU, including a matching device override.
Ordinary windows without an override already tried Vulkan first on main.
The construction difference therefore includes a headless startup saving
that those windows already had. It does not isolate stroke pipeline cost.

Each process starts with 5,000 independently built paths. It samples and
simplifies the center lines once, then rebuilds the zoomed scene on each frame.
The render target is 2560 × 1600 at scale 2. Each pair uses the same inputs.
The order alternates by case and repetition. The phases are independent and
retain all frames, including the first.

| Phase | Work per build |
| --- | --- |
| grid | 24 combinations of style, geometry, alpha and zoom/width, twice for 40 frames |
| cold | 40 fresh processes per wide translucent case, retaining frames 0–2 |
| mixed | Four wide translucent cases with alternating widths, layers, sharp turns, toolbar and overlays, twice for 40 frames |
| pipeline | Four wide translucent cases, twice for 40 frames, with a single final query readback |
| mixed-pipeline | Mixed scenes with a single final query readback |
| timestamps | Grid plus zoom 1 and width 2, twice for six frames with shader invocation counters disabled |
| tiles | Grid with a third arm forcing the candidate to use tiles, twice for four frames |
| quads | Eight runs of 40 frames with only quads |
| uncached | Four wide translucent cases twice for three frames with Mesa's shader disk cache disabled |

The cold phase measures a new process, device and renderer with normal driver
cache behavior. The separate uncached phase depends on Mesa. Neither phase
measures a reboot or guarantees a particular GPU power state.

## Reading the output

The raw CSV uses nanoseconds. Construction and total sequence time repeat in
each row of a process. Scene build includes clearing and finishing the scene.
Wall and thread CPU times cover that work through queue submission. Thread time
counts the calling thread only. GPU time sums timestamp differences within
render passes. It excludes staging copies before the pass. Sync time covers
scene build through synchronous query readback. In the pipelined phase,
interval measures the time between consecutive last-pass GPU timestamps,
including idle gaps. The first frame has no preceding timestamp. These are
offscreen measurements with no swapchain or display presentation.

Summary CSVs give milliseconds, nearest-rank p95 and counts above 16.667 ms.
Startup adds construction to first submission. Period divides a process's
total sequence time, including the final readback, by its frame count.
First is frame 0, transition is frames 1–2 and warm starts at frame 3.
Ratio CSVs divide candidate medians by baseline medians for every case.
Recompute summaries from saved data with e.g.
`script/stroke-board grid --summary-only`.

## Additional windows

Set `BOARD_SECOND_RENDERER=shared` or `BOARD_SECOND_RENDERER=reopened` when
running a built binary directly. After all timed frames, the benchmark creates
another renderer on the same device. The first renderer stays alive in shared
mode and is dropped first in reopened mode. Construction time goes to stderr
as `second_renderer_ns`. A submission of the last scene checks the new
renderer outside that timer.

```sh
STROKE_BOARD=default,curve,191,1.25,12,grid,1 BOARD_SECOND_RENDERER=shared \
    timeout 60 target/strokes/candidate.bin
```
