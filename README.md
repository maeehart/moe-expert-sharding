# MoE Expert Sharding for MI300X

Multi-stream persistent kernel dispatch for MoE (Mixture-of-Experts) FP8 blockscale kernels on AMD MI300X (gfx942).

## Key Finding

Splitting 256 experts into 8 groups of 32 and dispatching each group as a **persistent kernel on a separate HIP stream** achieves **19% speedup** over the best single-launch approach for DeepSeek R1 MoE at 16k tokens.

| Approach | 16k tokens | vs NPS single |
|---|---|---|
| PS single (AITER default) | 4285 us | 1.20x slower |
| NPS single | 3562 us | baseline |
| **8× PS 304WG on 8 streams** | **2875 us** | **19% faster** |

## Why It Works

- **MI300X has 8 XCDs**, each with 38 CUs and 32 MB L2 cache
- **Expert weights**: ~5.5 MB per expert (W1 + W2 in FP8)
- **Single persistent kernel**: 304 workgroups self-schedule via atomic counter → non-deterministic CU-to-expert mapping → L2 thrashing
- **8 persistent kernels × 304 WG**: each kernel self-schedules only its 32-expert subset → workgroups naturally cluster on XCD-local L2 → weights stay cached
- **Persistent dispatch is fast**: 304 WG dispatches in ~304 us (vs ~531 us for non-persistent with 531 blocks), so 8 kernels launch nearly simultaneously

## Architecture

```
┌─────────────────────────────────────────────────┐
│ CPU: Single C++ call dispatches all 8 kernels   │
│ via hipModuleLaunchKernel on 8 HIP streams      │
└────────────────┬────────────────────────────────┘
                 │
    ┌────────────┼────────────┐
    ▼            ▼            ▼
┌─────────┐ ┌─────────┐ ┌─────────┐
│Stream 0 │ │Stream 1 │ │Stream 7 │
│PS 304WG │ │PS 304WG │ │PS 304WG │
│E0-E31   │ │E32-E63  │ │E224-255 │
│atomicAdd│ │atomicAdd│ │atomicAdd│
│self-sched│ │self-sched││self-sched│
└─────────┘ └─────────┘ └─────────┘
    │            │            │
    └────────────┴────────────┘
                 │
         Shared output tensor
         (FP32 atomicAdd safe
          since expert subsets
          don't overlap in M)
```

## Files

- `moe_expert_sharding.py` — Main benchmark script comparing PS single, NPS single, and 8×PS multi-stream
- `fast_launch_ext.hip` — HIP C++ extension for low-overhead multi-stream dispatch (bypasses Python per-kernel overhead)
- `trace_comparison.json` — PyTorch profiler chrome trace showing all three approaches

## Usage

Requires AITER (https://github.com/ROCm/aiter) installed with MI300X ASM kernels.

```bash
# Run benchmark
HIP_VISIBLE_DEVICES=0 python moe_expert_sharding.py --benchmark -t 16000

# Run correctness check
HIP_VISIBLE_DEVICES=0 python moe_expert_sharding.py --correctness -t 16000

# Generate profiler trace
HIP_VISIBLE_DEVICES=0 python moe_expert_sharding.py --trace -t 16000
```

## Background

This work grew out of investigating L2 cache behavior for DeepSeek R1 MoE kernels on MI300X.
The MI300X's 8-XCD architecture means L2 cache is partitioned (32 MB per XCD, not shared).
With 256 experts × 5.5 MB weights each = 1.41 GB total, the entire weight set exceeds any
single XCD's L2. The key insight: by partitioning experts across streams and using persistent
kernels for fast dispatch, each XCD's workgroups naturally process a small expert subset whose
weights fit in local L2.
