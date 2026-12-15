# Pass-to-pass nondeterminism on the CPU workstation, 2026-12-09

The audit and the Paper 3 and Paper 4 referee reports recorded evaluation passes on identical inputs that disagreed by up to thousands of logits, and attributed the guard events to BF16. This note reports a reproduction and the cause. The mismatches are not caused by BF16 precision: they occur in FP32, in plain PyTorch without `transformers`, under two PyTorch builds, and with one thread. The cause was the memory running at its DDR5-6000 overclock profile, which failed Memtest86+; at the memory's default speed the check is bit-exact on both instruction-set paths (last two sections).

## Gemma-3-1B through the repository's own runner

`CachedTailRunner` on `google/gemma-3-1b-pt` (hook layer 17), 16 prompts, 20 passes per cell, each pass compared with the first. PyTorch `2.10.0.dev20251210+cu128` on CPU. Entries are the number of the 19 repeat passes that differ by more than 1e-3, with the largest difference in logits (or hidden-state units for the prefix row).

| Path | dtype | 1 thread | 4 threads | 8 threads |
|---|---|---|---|---|
| Tail forward, last 4 positions | BF16 | 0 | 0 | 0 |
| Prefix re-cache (hidden at hook) | BF16 | 0 | 0 | 0 |
| Full Hugging Face forward | BF16 | 1 (0.125) | 0 | 1 (1187.3) |
| Tail forward, FP32 head | BF16 | not run | not run | 0 |
| Tail forward, last 4 positions | FP32 | 0 | 0 | 2 (0.157) |
| Prefix re-cache (hidden at hook) | FP32 | 0 | 0 | 2 (6.56) |
| Full Hugging Face forward | FP32 | 0 | 3 (2653.9) | 19 (2195.3) |

All outputs were finite and the reference logits had magnitude about 26.7, so a difference of 1,000 to 2,600 is a corrupted pass and not rounding. In the last cell 18 of the 19 differing passes differ by less than 1 logit and one by 2,195.

## Plain PyTorch, no model

`scripts/check_cpu_determinism.py` pushes one fixed random input through a fixed 12-layer stack (linear maps, causal scaled-dot-product attention, GELU, RMS normalization, a 32,000-way head) and compares each pass with the first. Outputs have magnitude about 5.5.

| PyTorch build | Threads | Passes | FP32: passes differing > 1e-3 (max) | BF16: passes differing > 1e-3 (max) |
|---|---|---|---|---|
| 2.10.0.dev20251210+cu128 | 8 | 120 | 3 (0.092) | 1 (0.064) |
| 2.11.0+cpu | 8 | 120 | 3 (0.058) | 5 (0.054) |
| 2.11.0+cpu, second run | 8 | 120 | 4 (0.048) | 8 (0.115) |
| 2.11.0+cpu | 1 | 40 | 0 (7.7e-6, two passes nonzero) | 1 (0.031) |

In the second 8-thread run all 119 FP32 repeat passes differed from the first at the last-digit level, which means the first pass was itself the odd one. A run with the instruction set capped at AVX2 produced no output within its 250 s limit and gives no information.

## What this establishes and what it does not

Identical inputs to deterministic single-process arithmetic return different outputs in roughly 1 to 7 percent of passes, at about 1 percent of the output magnitude in the synthetic stack and occasionally at 100 times the output magnitude in the real model. The fault is below the model code and is common to two independent PyTorch builds, both dtypes and one thread, so it is not a BF16 property, not a `transformers` property and not specific to one PyTorch build. The synthetic stack shows only small corruptions; the very large ones appeared only in the full model forward, and why is unknown.

The candidates this does not separate are unstable hardware (memory errors, or CPU instability under a memory or boost profile) and a fault in a math library both builds share on this CPU. Tests that would separate them: a memory test from outside the operating system; the same script with memory and CPU boost profiles at stock settings; the same script on another machine; and a completed run with the instruction set capped below AVX-512.

## Consequences for the experiments

Every result produced on this machine is exposed, training included, since training passes through the same arithmetic and has no guard. The outcome-conditional guards in the Paper 3 and Paper 4 runners catch only corruptions large enough to cross their thresholds. Until the fault is removed, a single evaluation pass cannot be trusted at the 1e-2 level, which is above the size of the forgetting-KL and WikiText-KL values the manuscripts report for the span-confined arms. Re-running the experiments before this is resolved would reproduce the exposure.

## Second machine: Google Colab, 2026-12-09

The same stack (`notebooks/CPU_Determinism_Check_Colab.ipynb`) on a Colab CPU runtime: AMD EPYC 7B12, 8 logical CPUs, AVX2 without AVX-512, Linux, PyTorch `2.14.1+cpu`.

| dtype | Threads | Repeat passes | Passes differing from the first | Max difference |
|---|---|---|---|---|
| FP32 | 1 | 76 | 0 | 0.0 |
| FP32 | 8 | 119 | 0 | 0.0 |
| BF16 | 1 | 11 | 0 | 0.0 |
| BF16 | 8 | 42 | 0 | 0.0 |

None of the 248 repeat passes differed from the first, bit for bit. On the workstation the same check gave 1 to 8 differing passes per 120 in both dtypes. If the workstation's true rate were the lowest observed there (about 3 in 119), the chance of seeing 0 in 248 passes is about $(1 - 3/119)^{248} \approx 0.002$.

This shows the nondeterminism is not a property of PyTorch or of the computation. It is specific to the workstation or to the code path its CPU selects. It does not separate the two remaining explanations, because Colab's EPYC has no AVX-512, so the AVX-512 and AVX-512 BF16 kernels the workstation's Ryzen 9 9900X uses were never exercised there. The checks that would separate them are a memory test from outside the operating system, a run with memory and CPU boost profiles at stock, and a run on the workstation with AVX-512 disabled (for example `ATEN_CPU_CAPABILITY=avx2` and `ONEDNN_MAX_CPU_ISA=AVX2`, which timed out without output in the one earlier attempt and should be retried with more time). Until one of them resolves it, experiments should not be re-run on the workstation.

## Workstation with the AVX-512 path capped, 2026-12-09

Run by the author on the workstation with `ATEN_CPU_CAPABILITY=avx2` and `ONEDNN_MAX_CPU_ISA=AVX2`, PyTorch `2.11.0+cpu`, 8 threads, 120 passes.

| dtype | Passes differing from the first (any) | Differing > 1e-3 | Max difference | Seconds per pass |
|---|---|---|---|---|
| FP32 | 12 | 4 | 0.323 | 0.337 |
| BF16 | 119 | 119 | 0.360 | 1.988 |

The cap took effect for BF16: a pass took 1.99 s against 0.24 s uncapped, which is what losing the native AVX-512 BF16 kernels costs. With those kernels gone the BF16 output still varied, on every pass, so the AVX-512 BF16 path is not the cause. That 119 of 119 passes differ from the first suggests the first pass itself was the corrupted one, though one run cannot show that. The FP32 timing did not change (0.337 s against 0.347 s), which indicates FP32 matrix products still went through MKL's AVX-512 kernels, since `MKL_ENABLE_INSTRUCTIONS` was not set; the FP32 row therefore does not test the AVX-512 path.

Together with the clean Colab run, this points at the workstation's hardware or its firmware settings (memory timings and voltage, memory overclock profiles, CPU boost and curve settings) rather than a software path. It is not proof: a memory test from outside the operating system, or a clean run with memory and CPU profiles at stock, would settle it.

## Memory test: the cause is memory errors, 2026-12-09

Memtest86+ v9.10, run from outside the operating system on the workstation (Ryzen 9 9900X, 2 x 32 GB DDR5 Corsair CMK64GX5M2B6000C40, memory controller at DDR5-6000 CL40-40-40-77, which is the kit's overclock profile; BIOS 0825 of 2024-11-29), failed in one 24-minute pass with 9 errors: 2 in the own-address test, 1 in bus stress, 3 in random moving inversions, 3 in modulo-20. The bit-fade and block-move tests were clean.

Memory that returns wrong bits under load explains every observation above: corruptions that are rare, unrepeatable and independent of dtype, thread count, PyTorch build and instruction set, occasionally hitting a high-order bit (the 1,000 to 2,600 logit jumps), absent on another machine. The pass-to-pass mismatches are a hardware fault, not a numerical property of the code.

Consequences:

- Every number computed on this machine since the memory profile was set may contain silent errors, training included. Most evaluation corruptions are small, but the measured rate (several per hundred passes of a 12-layer stack) is high enough that no reported result from this machine can be treated as exact. Results that the guards flagged were the large corruptions; the small ones passed.
- Files written from memory on this machine (checkpoints, cached activations, result JSONs) may contain corrupted bytes. `git fsck --full` on the repository reported no corrupt objects after the test.
- The fix is a hardware one: run the memory at its JEDEC default speed (disable EXPO), and update the BIOS, whose memory-training code predates later AGESA releases for this platform. Then repeat Memtest86+ for at least four passes, then `scripts/check_cpu_determinism.py 8 120`, which should report zero differing passes. If errors remain at JEDEC speed, test each module alone to find a faulty one.

## After setting the memory to its default speed, 2026-12-09

With EXPO disabled (memory at its JEDEC default) the author reran the AVX2-capped check (`ATEN_CPU_CAPABILITY=avx2`, `ONEDNN_MAX_CPU_ISA=AVX2`, PyTorch `2.11.0+cpu`, 8 threads, 120 passes): 0 of 119 repeat passes differed in FP32 and 0 of 119 in BF16, bit for bit. The same configuration at the overclock profile had given 12 and 119. FP32 passes took 0.446 s against 0.337 s before, consistent with slower memory.

The uncapped default path (AVX-512 and the native BF16 kernels, which the experiments use) was then run at default memory speed with the same settings: 0 of 119 repeat passes differed in FP32 and 0 of 119 in BF16, bit for bit, at 0.368 s and 0.253 s per pass. Both instruction-set paths are now deterministic on this machine, so the memory overclock profile was the cause. A Memtest86+ run of at least four passes at the default setting has not yet been recorded here and remains the remaining confirmation.

Update (2026-12-15): The author completed the four-pass Memtest86+ check at default memory speed with zero errors, closing the remaining hardware confirmation noted in the prior paragraph.
