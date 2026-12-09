# cuRDES

CUDA Rocket Descent with Evolution Strategies.

## Specs
- **Cluster:** UF HiPerGator
- **GPU:** NVIDIA L4 (`sm_89`, 58 SMs, 48 MB L2)
- **CUDA Version:** Runtime 13.2 / Driver 13.2
- **Modules:** `module load cuda`

## Build
Default `-O3` binary (for baseline, coalesced, tiled, and coarsened kernels):
```bash
make clean && make
```

Compiler-flag optimization (`--use_fast_math`):
```bash
make clean
make NVFLAGS="-O3 -std=c++17 -arch=sm_89 --use_fast_math"
```

## Usage
```bash
./rocket check [--kernel <name>] [--inject-bug]
./rocket check-one <N> <seed> [--kernel <name>] [--inject-bug]
./rocket bench <N> <seed> <reps> [--kernel <name>] [--gpus <P>] [--skip-check]
./rocket analysis <N> <seed> <reps>
./rocket train <N> <seed> <generations>
```

- `<N>`: population size (each member runs 32 eps of 250 steps)
- `<seed>`: uint32_t RNG seed
- `<name>`: `baseline` | `coalesced` | `tiled` | `coarsened`

## Verification and Correctness
Run the full verification suite against the double-precision CPU reference (N in {6, 32, 1024}, seed in {1, 2}, tolerance: relative L2 <= 1e-4, update cosine similarity >= 0.99):
```bash
./rocket check --kernel baseline
./rocket check --kernel coalesced
./rocket check --kernel tiled
./rocket check --kernel coarsened
```

Verify that the check catches broken physics (reverses gravity in reference):
```bash
make check-bug
```

Verify there are no memory errors on a non-multiple population size:
```bash
compute-sanitizer ./rocket check-one 100 1 --kernel baseline
```

## Benchmarks and Analysis
### Single-GPU Kernel Benchmarks
```bash
./rocket bench 10240 1 20 --kernel baseline
./rocket bench 10240 1 20 --kernel coalesced
./rocket bench 10240 1 20 --kernel tiled
./rocket bench 10240 1 20 --kernel coarsened
```

### L4 Copy Ceiling and End-to-End CPU vs GPU  Speedup
```bash
./rocket analysis 10240 1 20
```

### Multi-GPU Scaling (2x NVIDIA L4)
Submit the Slurm batch script (that requests 2 L4 GPUs on one node) and read the generated `logs/multi_gpu_<job_id>.log`:
```bash
sbatch bench_multi.slurm // will output "Submitted batch job <job_id>"
```
20-ish seconds later...
```bash
cat logs/multi_gpu_<job_id>.log
```

Or run on a 2-GPU allocation:
```bash
./rocket bench 10240 1 20 --gpus 1
./rocket bench 10240 1 20 --gpus 2
./rocket bench 40960 1 20 --gpus 1
./rocket bench 40960 1 20 --gpus 2
```

### Full ES Training Run
```bash
./rocket train 1024 12345 500
```

## Repository Structure
- `src/`
	- `config.h`: Network size, episode count, and ES hyperparameters
	- `rng.h`: Counter-based `__host__ __device__` RNG
	- `policy.h`: 6 -> 8 -> 3 MLP forward pass and extra rocket physics clamping stuff
	- `sim.h`: Most of the rocket physics stuff and reward function
	- `es.h`, `es.cpp`: Host weight builder and double-precision ES update
	- `kernels.h`, `kernels.cu`: Baseline, coalesced, tiled, coarsened, and ES update CUDA kernels
	- `verify.h`, `verify.cpp`: Double-precision CPU reference check and cosine similarity gate
	- `main.cu`: CLI for `check`, `check-one`, `bench`, `analysis`, and `train`
- `Makefile`: Build and check targets
- `bench_multi.slurm`: Slurm script for 2-GPU scaling on HiPerGator
- `logs/`: raw timing, compute-sanitizer, Nsight Compute, and multi-GPU logs
