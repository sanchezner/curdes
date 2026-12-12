# cuRDES: GPU-Accelerated Evolution Strategies for Reinforcement Learning Rocket Descent

**Sanchezner Orange**

December 9, 2026

## 1. Problem and Baseline

### 1.1 Application

This project trains a small neural network policy to land a 3D rocket using Evolution Strategies (ES). The environment simulates position, velocity, gravity, and thrust over a 250-step horizon, and the reward penalizes distance from the pad, impact speed, and fuel used, while rewarding soft landings. Because ES doesn't require backpropagation, evaluates thousands of episode rollouts independently, and computes a simple gradient approximation, this problem is highly parallelizable.

### 1.2 Baseline Implementation

The baseline assigns one GPU thread per episode, and the weights for each member's neural network are stored in global memory in a naive `[member][param]` format. Each thread calculates its member ID (`t % N`), reads the 83 neural network parameters from global memory, runs the 250-step physics simulation, and writes a single float back to global memory.

## 2. Correctness and Verification

To make sure optimization doesn't break the physics or network logic, the verification suite compares GPU results against a CPU reference.

- **Reference:** A host-side double-precision implementation of the simulator and update step acts as the ground truth.
- **Metrics and tolerance:** The evaluation compares the GPU single-precision results to the CPU double-precision results via a relative L2 norm with a tolerance of `1e-4`. It also computes the cosine similarity between the GPU and CPU parameter update vectors, requiring a match of 0.99 or more.
- **Edge testing:** The suite tests population sizes N of 6, 32, and 1024 (including non-multiples of block size) and seeds 1 and 2, and ensures no `compute-sanitizer` errors. It also includes an `--inject-bug` flag that reverses gravity to prove that the check catches broken physics.

## 3. Optimization Log

| Optimization | Median time (ms) | Speedup vs. 2.0654 ms baseline |
|---|---|---|
| Coalescing | 1.9261 | 1.07x |
| Tiled shared memory | 4.2287 | 0.49x |
| Coarsening | 2.0296 | 1.02x |
| Fast math | 1.1418 | 1.81x |

Multi-GPU results are reported separately in 3.5.

### 3.1 Coalescing

**Hypothesis:** The weight-read traffic is the bottleneck, so changing the layout from member-major (`[member][param]`) to parameter-major (`[param][member]`) should shift the baseline kernel from memory-bound to compute-bound, giving a large speedup.

**Mechanism:** Changed the global weight buffer layout from MemberMajor (`weights[member * param_count + p]`) to ParamMajor (`weights[p * N + member]`).

**Result:** 1.9261 ms (1.07x).

### 3.2 Tiled Shared Memory

**Hypothesis:** While investigating the coalescing results, I found that every thread allocates `float w[83]` locally, so the compiler puts all 83 weights into registers. NVIDIA L4s allow 65,536 registers and 48 warps per SM; 128 registers per thread caps each SM at 16 resident warps out of 48, giving a theoretical occupancy of 33.3%. If I instead used one warp per member, so that all 32 episodes shared a copy of `s_w[83]`, register usage would be much lower and theoretical occupancy should rise from 33.3% to over 80%.

**Mechanism:** Assigned one warp per member and one lane per episode (`episodes_per_member = 32`). Each warp loads its member's 83 weights into shared memory (`__shared__ float s_w[4][83]`) once per block, synchronizes with `__syncwarp()`, and reuses the shared tile across all 250 steps, with a warp-wide sync (`__all_sync`) once all 32 episodes finish.

**Result:** 4.2287 ms (0.49x).

### 3.3 Coarsening

**Hypothesis:** In the tiled implementation, `forward()` read `w[p]` from shared memory 83 times per step, so I assumed the warp was stalling on load instructions even though occupancy was at 100%. It also had 32 lanes fly 32 different random starting states, as opposed to the baseline lanes flying the same episode with slightly different weights. The tiled warp therefore stayed active until the slowest rocket landed while already-landed lanes waited. Keeping the 83 weights in per-thread registers avoids the tiled kernel's shared memory load bottleneck, and assigning C = 4 episodes per thread amortizes the global load by 4x (327,680 loads to 81,920).

**Mechanism:** Kept the 83 weights in registers (loaded coalesced from the ParamMajor layout) and assigned C = 4 episodes per thread with `__launch_bounds__(128, 4)`, reducing the total thread count by 4x and amortizing the global weight load across 4 serial episodes with `__all_sync(__activemask(), s.landed)`.

**Result:** 2.0296 ms (1.02x).

### 3.4 Fast Math

**Hypothesis:** `--use_fast_math` speeds up GPU math, and because the 250-step loop is compute-bound by 3 `sqrt()` calls and 2 divisions per step in `forward()` and `step()`, this should give a large speedup.

**Mechanism:** Recompiled the baseline kernel with `NVFLAGS="-O3 -std=c++17 -arch=sm_89 --use_fast_math"` and verified against the double-precision CPU reference via relative L2 and cosine similarity.

**Result:** 1.1418 ms (1.81x).

### 3.5 Multi-GPU Scaling

**Hypothesis:** Since the work is split across 2 GPUs, I expect execution time to be cut in half.

**Mechanism:** Split the population N across 2 NVIDIA L4 GPUs on a single node using `cudaSetDevice` and CUDA streams. Each GPU runs `baseline_kernel` (with `--use_fast_math`) independently on its N/2 members and sends its episode returns to GPU 0 with `cudaMemcpyPeerAsync`.

**Results:**

| N | Episodes | 1 GPU (ms) | 2 GPUs (ms) | Speedup | Efficiency | Communication (ms) | Verification |
|---|---|---|---|---|---|---|---|
| 10,240 | 327,680 | 1.1407 | 0.6527 | 1.75x | 87.4% | 0.0626 (9.6%) | PASS |
| 40,960 | 1,310,720 | 5.3678 | 2.4789 | 2.17x | 108.3% | 0.1579 | PASS |

For N = 10,240: relative L2 = `2.162e-07`, cosine similarity = `1.000000`.

## 4. Analysis

### 4.1 Arithmetic Intensity

- **Compute:** Each step runs about 190 FLOPs in `forward()` and 23 FLOPs in `step()`, for 213 FLOPs per step. Over 250 steps, one thread performs about 53,250 FLOPs and a warp about 1.7M.
- **Memory:** Each thread reads 83 weights (332 B) once and writes 1 return (4 B), for 10,752 B of useful traffic per warp.

$$I = \frac{53{,}250 \text{ FLOPs}}{336 \text{ B}} \approx 158 \text{ FLOPs/B}$$

This is above the L4's ridge point of 30.3 TFLOPs ÷ 300 GB/s = 101 FLOPs/B. Under uncoalesced DRAM reads, intensity would drop to 20.0 FLOPs/B, but the L4's 48 MB L2 cache holds the 3.4 MB weight buffer on chip, making the kernel compute-bound.

### 4.2 Achieved Throughput and Occupancy

**Peak vs. achieved throughput**

- **Compute:** At N = 10,240, the baseline runs in 2.0654 ms and reaches 39.7B episode-steps per second (about 8.5 TFLOPs, or 27.9% of the L4's FP32 peak). With `--use_fast_math`, runtime drops to 1.1418 ms and throughput increases to 71.7B episode-steps per second (about 15.3 TFLOPs, or 50.5% of peak).
- **Memory:** The measured 128 MB device-to-device copy ceiling on the L4 is 231 GB/s (77% of the L4's 300 GB/s peak). Because the 3.40 MB weight array fits in L2 and returns are 1.31 MB, minimum DRAM traffic is only 4.71 MB, giving a bandwidth of 4.1 GB/s (1.8% of the copy ceiling). Counting all per-thread weight reads without L2 reuse, bandwidth still only reaches 96.4 GB/s (41.7% of the copy ceiling), confirming that the kernel is compute-bound.

**Theoretical vs. achieved occupancy**

By querying `ptxas -v`, I found that `baseline_kernel` uses 117 registers per thread (0 spills) and the coalesced and coarsened kernels use 128 registers per thread (0 spills), capping theoretical occupancy at 16/48 = 33.3%. `tiled_kernel` drops register usage to 40 registers per thread (via 1,328 B of shared memory per block) and reaches 48/48 warps, for a theoretical occupancy of 100%.

**End-to-end speedup**

- At N = 10,240, the double-precision CPU reference takes 2,617.38 ms. The `--use_fast_math` GPU kernel takes 1.1739 ms (2,229.7x speedup), while end-to-end execution, including host-to-device weight copies and device-to-host return copies, takes 1.4435 ms (1,813.2x speedup).
- PCIe transfers add 0.2697 ms (18.7% of end-to-end time). By Amdahl's Law, once GPU compute is accelerated by over 2,000x, the unaccelerated PCIe copy fraction caps the end-to-end gains. This is why the full training loop (`./rocket train`) keeps weights and returns GPU-resident across generations instead of copying them back to the host every iteration.

### 4.3 Bottleneck

The kernel is compute-bound. Even at 33.3% occupancy, the 250-step inner loop performs no memory instructions when weights are in registers, so execution time depends entirely on FP32 FMA latency. This was confirmed by the 1.66x speedup from `--use_fast_math`.

### 4.4 The Miss

The tiled shared memory kernel, to my surprise, failed to beat the baseline (0.49x). I initially thought the kernel was memory-bound because the weights were stored in the naive format in global memory, so I attempted to tile them in shared memory. This cut registers from 117 to 40 but regressed by 2.05x, because it replaced zero-latency register reads with 20,750 shared-memory instructions per thread and introduced warp divergence by mapping 32 different random starting states to the 32 lanes of a warp.

## 5. Contribution Statement and AI Disclosure

### 5.1 Contributions

- **Sanchezner Orange:** Designed and implemented the 3D rocket descent simulator, counter-based RNG, CPU reference, verification suite, GPU ES training loop, optimization kernels, multi-GPU scaling, profiling, and report.

### 5.2 AI Disclosure

- Used Gemini Neon and Claude Sonnet 5.5 to explain the concept of this project, including what evolution strategies were (because every source I looked through had so much math) and the idea of scaling and speeding them up. Both referenced *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning*, which I verified their claims against.
- Used Claude Sonnet 5.5 to help me write a counter-based RNG from scratch to avoid dependencies, help me fix gravity simulation code I sourced from Kavan (see references) to be applicable to this project, and generate the `printf`s for each of the benchmarks/checks (nothing to do with kernels).
- Used Gemini Neon to help diagnose register/L2 bottlenecks from `ptxas` and benchmark results.
- Used Gemini Neon to teach me why `--use_fast_math` gave such a high speedup. It introduced me to Special Function Units, allowing me to conclude that my baseline wasn't memory-bound as I initially thought. I verified the result by reading NVIDIA developer forums and GitHub issues.

## 6. References

- Lecture/lab slides
- https://arxiv.org/abs/2509.24372
- https://github.com/Howuhh/evolution_strategies_openai
- https://github.com/VsonicV/es-at-scale
- https://github.com/kavan010/gravity_sim/blob/main/gravity_sim.cpp
- https://www.techpowerup.com/gpu-specs/l4.c4091
- https://joseprupi.github.io/misc/2024/07/08/cosine-similarity-simd-implementation.html
- https://lumetta.ece.illinois.edu/408-Sum24/slide-copies/ece408-lecture6-more-on-tiling-Sum24.pdf
- https://lumetta.ece.illinois.edu/408-Sum24/slide-copies/ece408-lecture7-dram-Sum24.pdf
- https://lumetta.ece.illinois.edu/508/slides/lecture3.pdf
- https://www.abhik.ai/concepts/gpu-computing/thread-coarsening
- https://stackoverflow.com/questions/17710644/cuda-optimisation-kernel-launch-conditions
- https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-votefunctions
- https://bittla.medium.com/gpu-laws-of-performance-when-to-use-amdahl-gustafson-moore-and-more-93e08fe9679b
- https://www.speechmatics.com/company/articles-and-news/timing-operations-in-pytorch
- https://stackoverflow.com/a/7881320
- https://www.datainterview.com/courses/gpu-programming/measure-it
- https://guillesanbri.com/CUDA-Benchmarks/
- https://forums.developer.nvidia.com/t/use-fast-math/18471/2
- https://github.com/getkeops/keops/issues/333
- https://www.cudahandbook.com/book/ch4/ptxas-the-ptx-assembler