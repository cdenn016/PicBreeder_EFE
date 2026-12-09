# Pass-to-pass nondeterminism on the CPU workstation, 2026-12-09

The audit and the Paper 3 and Paper 4 referee reports recorded evaluation passes on identical inputs that disagreed by up to thousands of logits, and attributed the guard events to BF16. This note reports a reproduction. The mismatches are not caused by BF16 precision: they occur in FP32, in plain PyTorch without `transformers`, under two PyTorch builds, and with one thread. The cause was not identified. FP32 evaluation and an FP32 `lm_head` do not remove the problem.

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
