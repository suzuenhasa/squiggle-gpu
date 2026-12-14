> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# squiggle-gpu

**Zero-dependency CUDA C++17 Compressed-in-Place Oxford Nanopore Direct-Squiggle Aligner (VBZ-Delta GPU Decode + Systolic-Wavefront Subsequence DTW).**

Inspired by `RawHash2` (CMU-SAFARI), `Uncalled4`, and `SquiggleFilter`.

## Why This Exists

Basecalling raw Oxford Nanopore electrical current ("squiggles") into FASTQ files requires heavy neural networks and generates huge intermediate files on disk. For real-time selective sequencing ("Read Until") and low-storage workflows, raw electrical current can instead be **decompressed in-place inside GPU VRAM** and matched **directly against a reference pore-model squiggle** — with **zero neural basecalling and zero FASTQ written to disk**.

`squiggle-gpu` implements two fused CUDA C++ kernels (0 compiler warnings):
1. **`vbz_delta_decompress_kernel` (Mode 0):** Decodes lossless ZigZag Delta-Varint compressed nanopore signals directly in GPU VRAM into calibrated picoampere (`pA`) float32 arrays.
2. **`gpu_sdtw_align_kernel` (Mode 1):** Exact **Systolic-Wavefront CUDA Subsequence Dynamic Time Warping (sDTW)** — 1 thread per query event (`Q = 256`) stepping along the anti-diagonal wavefront in registers + `2 KB` shared memory, aligning raw electrical current events directly against the official ONT R9.4.1 6-mer pore-model reference genome.

## Real Oxford Nanopore R9.4.1 Benchmark (`multi_fast5_zip.fast5` + Official ONT 6-mer Pore Model)

Evaluated on 10 real genomic ONT R9.4.1 reads (`1,548,931` raw 4 kHz ADC current samples; `149,439` reference bases) on an RTX 2070:

| Pipeline Stage | Workload | `squiggle-gpu` (RTX 2070) | Throughput | Verification vs. CPU |
| :--- | :--- | ---: | ---: | :---: |
| **In-Place VBZ-Delta GPU Decode** | `1,548,931` raw samples (`3.10 MB → 1.62 MB`, `1.91×`) | **4.7 ms** | **329.0M samples/s** (`160×` live MinION!) | **`0.00e+00 pA`** (bit-exact lossless) |
| **Systolic-Wavefront Direct sDTW** | `95` blind 256-event squiggles × `149,439` bp (`3.63B` DP cells) | **52.4 ms** (`0.55 ms`/read) | **69.39 GCUPS** (`1,813` reads/s) | **`abs_err = 9.53e-08`**, exact `pos = 342/342` (**95,537×** vs. CPU Python) |
| **Blind Zero-Basecall Mapping Accuracy** | `95` raw electrical windows across `149.5 kb` | **94 / 95 exact (`98.9%`)** | Mean true cost `0.364` vs. 2nd-best `0.495` | **Zero DNA bases given; zero FASTQ on disk** |

### Scaling Note
Pure exhaustive sDTW scales linearly with reference length $R$ (`~0.11 ms`/read on a `30 kb` viral genome; `~17 ms`/read on a `4.6 Mb` bacterial genome). Scaling to a `3.1 Gbp` human genome requires pairing `gpu_sdtw_align_kernel` with a GPU quantized-signal seed-and-chain prefilter (planned next step).

## Build & Run
```bash
make ARCH=sm_75
python3 run_squiggle_gpu.py
```

## License
GNU General Public License v3.0 (GPL-3.0) — aligned with `CMU-SAFARI/RawHash`.
