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
The construction and startup differences include a headless saving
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

## Compare Linux stroke milestones

Use `script/stroke-rounds` and `script/stroke-report` for a complete comparison.
Each campaign rebuilds main, the last Metal-only revision on Linux and the six
Linux milestones. The numbers come from a single interleaved campaign. Keep
results from other campaigns separate.

Run on a quiet Linux host with Python 3.10+, the GPUI development
dependencies, Vulkan, GPU timestamps and pipeline statistics. The example below
uses two Mesa RADV devices. Supply the actual GPU IDs, PCI addresses and
environment variables for this machine. The example's device addresses are
illustrative. Keep other builds, tests and measurements stopped throughout.
Use a fresh output directory for each campaign.

```bash
export STROKE_OUT=target/rounds
python3 script/stroke-rounds build --output "$STROKE_OUT"
```

For each phase, select the matching adapter before launching the runner. This
example assumes Mesa, supports resuming between launches and keeps each
measurement command under five minutes. A return code of 75 means that the
runner saved its progress. Other errors stop the campaign.

```bash
set -euo pipefail
for phase in smoke quick grid cold mixed pipeline mixed-pipeline quads uncached tiles \
             igpu-smoke igpu-quick igpu igpu-pipeline resume; do
    pci=0000:03:00.0
    if [[ "$phase" == igpu* ]]; then pci=0000:0f:00.0; fi
    export GPUI_DEVICE_ID="$(cat "/sys/bus/pci/devices/$pci/device")"
    export DRI_PRIME="pci-${pci//:/_}!"
    if [[ -e "$STROKE_OUT/$phase.csv" ]]; then continue; fi
    while true; do
        timeout 295 python3 script/stroke-rounds "$phase" \
            --pci "$pci" --output "$STROKE_OUT" && break
        code=$?
        if [[ $code != 75 ]]; then exit "$code"; fi
    done
done
python3 script/stroke-report "$STROKE_OUT"
```

For another iteration, append `--add COMMIT` to both the build and each
measurement command. Repeat the option in chronological order for additional
commits. Rerun all revisions using the same fixture. The milestone runner
uses source exports, requires a release build with `bench-support` and
rejects `test-support`. Main and the Metal-only starting revision need the
same compatibility edits to supply profiling accessors and select the tile
API. Neither gets the segment implementation.

The runner rotates revision order across cases and reverses each case on the
second pass. For eight revisions each slot occurs equally often in the grid.
Smaller subsets or an extra revision can leave an imbalance. The raw rows
record slots, UTC launch times and device power. A guard repeats individual
launches that overlap a detected Rust build and preserves those rows separately.
It cannot catch all background work. No slow frame is removed based on timing.

- **Smoke and quick** check the route, invocations and images on each GPU.
  All timed phases use timestamps without pipeline statistics.
- **Grid** uses the 24 configurations above. **Cold** uses 40 fresh processes
  per wide translucent case with frames 0–2. **Resume** uses eight launches
  of the default wide translucent curve after PCI runtime suspension. The
  resume phase needs a discrete GPU capable of runtime suspend.
- **Mixed, pipeline and mixed-pipeline** use four wide translucent cases.
  **Tiles** forces those four through the fallback renderer. **Quads** is a
  control with no strokes. **Uncached** disables Mesa's shader cache before
  constructing the renderer.
- **Integrated** repeats two wide translucent curves, four mixed cases, two
  opaque wide curves and a translucent hairline curve, with and without
  pipelining. Compare only matching cases across GPUs.
- The runner saves final-frame image hashes after the timed sequence for the
  grid, mixed and integrated sets. Quick saves frame-zero pixels in `pixels/`
  for inspection. Keep stimulus validation and benchmark data together.
  A hash discrepancy requires pixel analysis before accepting a speedup.

Open `report.html` for the comparison. The report can be regenerated without
a GPU from the CSVs, build manifest, feature trees, protocol hashes, adapter
records and the same scripts. `summary.csv` includes the raw sample count,
median, nearest-rank p95, maximum and exact misses over 16.667 ms. Process
metrics have no frame budget. `paired.csv` compares launch medians within
the same case and repetition. The grid interval estimate resamples cases,
not individual frames. A change in the set of revisions, workload, driver,
device or metric needs a new campaign.

### Resident memory on Linux

After smoke and quick in a milestone campaign, keep the same RADV device
selection and run the following command with three segment builds.

```sh
timeout 295 python3 script/stroke-retention --output target/rounds --gpu discrete R6 R7 R8
```

Use `--gpu integrated` with the integrated selection after its smoke and
quick checks. Each build runs once in each of six launch orders with the
Mesa cache enabled and disabled. The three-frame default translucent wide
curve case blocks at the final image write. The script reads resident and
anonymous memory from `smaps_rollup`, the process high-water mark from
`status`, and the number of blocking pool threads then and 1.2 seconds
later. All launches must produce identical image hashes. Compare the idle
samples in the resulting retention CSV. They include the live renderer
and its readback image. Use the regular campaign to compare timing.

The five-minute limit includes time spent waiting for competing builds.
An interrupted attempt leaves a `.partial` file. Rerunning preserves that
file with a timestamp and restarts the six orders. Samples that overlap
a detected build go to `.interrupted` and are retried. Those rows use the
same columns as the completed CSV, without a header.
