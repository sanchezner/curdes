#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include <algorithm>
#include "config.h"
#include "rng.h"
#include "sim.h"
#include "es.h"
#include "verify.h"
#include "kernels.h"

static const char* get_version_name(KernelVersion v) {
	switch (v) {
		case KernelVersion::Baseline:
			return "baseline";
		case KernelVersion::Coalesced:
			return "coalesced";
		case KernelVersion::Tiled:
			return "tiled";
		case KernelVersion::Coarsened:
			return "coarsened";
	}

	return "unknown";
}

static Layout get_layout(KernelVersion v) {
	return (v == KernelVersion::Coalesced || v == KernelVersion::Coarsened) ? Layout::ParamMajor : Layout::MemberMajor; // tiled uses Layout::MemberMajor
}

static void launch_rollout(KernelVersion v, const float* d_weights, float* d_returns, int N, uint32_t seed, uint32_t generation, int steps) {
	switch (v) {
		case KernelVersion::Baseline:
			launch_baseline(d_weights, d_returns, N, seed, generation, steps);
			break;
		case KernelVersion::Coalesced:
			launch_coalesced(d_weights, d_returns, N, seed, generation, steps);
			break;
		case KernelVersion::Tiled:
			launch_tiled(d_weights, d_returns, N, seed, generation, steps);
			break;
		case KernelVersion::Coarsened:
			launch_coarsened(d_weights, d_returns, N, seed, generation, steps);
			break;
	}
}

static std::vector<float> run_gpu(KernelVersion version, const std::vector<float>& weights, int N, uint32_t seed, uint32_t generation) {
	const int total = N * episodes_per_member;

	float* d_weights = nullptr;
	float* d_returns = nullptr;

	cudaMalloc((void**)&d_weights, weights.size() * sizeof(float));
	cudaMalloc((void**)&d_returns, total * sizeof(float));
	cudaMemcpy(d_weights, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice);

	launch_rollout(version, d_weights, d_returns, N, seed, generation, default_steps);
	cudaGetLastError();
	cudaDeviceSynchronize();

	std::vector<float> returns(total);
	cudaMemcpy(returns.data(), d_returns, total * sizeof(float), cudaMemcpyDeviceToHost);

	cudaFree(d_weights);
	cudaFree(d_returns);

	return returns;
}

static std::vector<float> make_check_base(uint32_t seed) {
	std::vector<float> base(param_count, 0.0f);

	for (int p = 0; p < param_count; p++) {
		base[p] = 5.0f * perturbation(seed, 0xFFFFFFFFu, 0, p);
	}

	base[82] = 20.0f;
	return base;
}

static bool run_check(KernelVersion version, int N, uint32_t seed, bool inject_bug) {
	const uint32_t generation = 0;

	std::vector<float> base = make_check_base(seed);
	std::vector<float> weights_ref = build_weights(base, seed, generation, N, Layout::MemberMajor);
	std::vector<float> weights_gpu = build_weights(base, seed, generation, N, get_layout(version));
	std::vector<float> gpu_returns = run_gpu(version, weights_gpu, N, seed, generation);

	return check_episodes(weights_ref, gpu_returns, N, seed, generation, inject_bug);
}

static int run_bench(KernelVersion version, int N, uint32_t seed, int reps, bool skip_check) {
	const uint32_t generation = 0;
	const int warmup = 3;
	const int total = N * episodes_per_member;

	std::vector<float> base = make_check_base(seed);
	std::vector<float> weights_ref = build_weights(base, seed, generation, N, Layout::MemberMajor);
	std::vector<float> weights_gpu = build_weights(base, seed, generation, N, get_layout(version));

	if (!skip_check) {
		std::vector<float> gpu_returns = run_gpu(version, weights_gpu, N, seed, generation);

		if (!check_episodes(weights_ref, gpu_returns, N, seed, generation, false)) {
			printf("correctness check failed, not timing\n");
			return 2;
		}
	}

	float* d_weights = nullptr;
	float* d_returns = nullptr;
	cudaMalloc((void**)&d_weights, weights_gpu.size() * sizeof(float));
	cudaMalloc((void**)&d_returns, total * sizeof(float));
	cudaMemcpy(d_weights, weights_gpu.data(), weights_gpu.size() * sizeof(float), cudaMemcpyHostToDevice);

	cudaEvent_t start;
	cudaEvent_t stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	for (int i = 0; i < warmup; i++) {
		launch_rollout(version, d_weights, d_returns, N, seed, generation, default_steps);
	}
	cudaGetLastError();
	cudaDeviceSynchronize();

	std::vector<float> ms(reps);

	for (int r = 0; r < reps; r++) {
		cudaEventRecord(start);
		launch_rollout(version, d_weights, d_returns, N, seed, generation, default_steps);
		cudaEventRecord(stop);
		cudaEventSynchronize(stop);
		cudaEventElapsedTime(&ms[r], start, stop);
	}
	cudaGetLastError();

	std::sort(ms.begin(), ms.end());

	float median = (reps % 2 == 1) ? ms[reps / 2] : 0.5f * (ms[reps / 2 - 1] + ms[reps / 2]);

	long long actual_steps = 0;

	for (int m = 0; m < N; m++) {
		const float* w = &weights_ref[m * param_count];
		for (int e = 0; e < episodes_per_member; e++) {
			int landing_step = -1;
			run_episode<float>(w, seed, generation, e, default_steps, nullptr, gravity, &landing_step);
			actual_steps += (landing_step < 0) ? default_steps : landing_step;
		}
	}

	double episode_steps = static_cast<double>(actual_steps);

	printf("%s, N = %d (%d episodes), seed = %u, %d timed runs after %d warm-up\n", get_version_name(version), N, total, seed, reps, warmup);
	printf("	min %.4f ms	median %.4f ms	max %.4f ms\n", ms.front(), median, ms.back());
	printf("	median throughput: %.1f million episode-steps per second\n", episode_steps / (median * 1e-3) / 1e6);

	cudaEventDestroy(start);
	cudaEventDestroy(stop);
	cudaFree(d_weights);
	cudaFree(d_returns);

	return 0;
}

static int run_train(int N, uint32_t seed, int generations) {
	const int total = N * episodes_per_member;

	std::vector<float> base(param_count, 0.0f);

	float* d_base = nullptr;
	float* d_weights = nullptr;
	float* d_returns = nullptr;

	cudaMalloc((void**)&d_base, param_count * sizeof(float));
	cudaMalloc((void**)&d_weights, N * param_count * sizeof(float));
	cudaMalloc((void**)&d_returns, total * sizeof(float));

	cudaMemcpy(d_base, base.data(), param_count * sizeof(float), cudaMemcpyHostToDevice);

	printf("Starting training: N = %d, seed = %u, generations = %d\n", N, seed, generations);

	for (int generation = 0; generation < generations; generation++) {
		launch_build_weights(d_base, d_weights, N, seed, generation, Layout::MemberMajor);
		launch_baseline(d_weights, d_returns, N, seed, generation, default_steps);

		if (generation % 25 == 0 || generation == generations - 1) {
			cudaMemcpy(base.data(), d_base, param_count * sizeof(float), cudaMemcpyDeviceToHost);

			int landed_count = 0;
			double mean_base_fitness = 0.0;

			for (int e = 0; e < episodes_per_member; e++) {
				bool landed = false;
				float score = run_episode<float>(base.data(), seed, generation, e, default_steps, &landed);
				mean_base_fitness += score;
				if (landed) {
					landed_count++;
				}
			}

			mean_base_fitness /= episodes_per_member;
			double landing_fraction = static_cast<double>(landed_count) / episodes_per_member;

			printf("Generation %3d | Base fitness: %9.4f | Landed fraction: %.2f\n", generation, mean_base_fitness, landing_fraction);
		}

		launch_es_update(d_base, d_returns, N, seed, generation);
	}

	cudaFree(d_base);
	cudaFree(d_weights);
	cudaFree(d_returns);
	return 0;
}

static void print_device() {
	int device = 0;
	cudaDeviceProp prop;
	cudaGetDevice(&device);
	cudaGetDeviceProperties(&prop, device);

	int runtime_version = 0;
	int driver_version = 0;
	cudaRuntimeGetVersion(&runtime_version);
	cudaDriverGetVersion(&driver_version);

	printf("GPU: %s (sm_%d%d), %d SMs\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
	printf("CUDA runtime %d.%d, driver %d.%d\n", runtime_version / 1000, (runtime_version % 100) / 10, driver_version / 1000, (driver_version % 100) / 10);
}

int main(int argc, char** argv) {
	if (argc < 2) {
		printf("usage:\n"
			"	rocket check\n"
			"	rocket check-one N seed [--inject-bug]\n"
			"	rocket bench [N] [seed] [reps] [--skip-check]\n");
		return 1;
	}

	bool inject_bug = false;
	bool skip_check = false;
	KernelVersion version = KernelVersion::Baseline;
	for (int i = 2; i < argc; i++) {
		if (std::strcmp(argv[i], "--inject-bug") == 0) {
			inject_bug = true;
		} else if (std::strcmp(argv[i], "--skip-check") == 0) {
			skip_check = true;
		} else if (std::strcmp(argv[i], "--kernel") == 0 && i + 1 < argc) {
			if (std::strcmp(argv[i + 1], "baseline") == 0) {
				version = KernelVersion::Baseline;
			} else if (std::strcmp(argv[i + 1], "coalesced") == 0) {
				version = KernelVersion::Coalesced;
			} else if (std::strcmp(argv[i + 1], "tiled") == 0) {
				version = KernelVersion::Tiled;
			} else if (std::strcmp(argv[i + 1], "coarsened") == 0) {
				version = KernelVersion::Coarsened;
			} else {
				printf("unknown kernel: %s\n", argv[i + 1]);
				return 1;
			}
			i++;
		}
	}

	print_device();

	if (std::strcmp(argv[1], "check") == 0) {
		const int sizes[] = {6, 32, 1024};
		const uint32_t seeds[] = {1, 2};

		bool all_pass = true;

		for (int N : sizes) {
			for (uint32_t seed : seeds) {
				if (!run_check(version, N, seed, inject_bug)) {
					all_pass = false;
				}
			}
		}

		printf("\nsuite: %s\n", all_pass ? "ALL PASS" : "FAILED");
		return all_pass ? 0 : 2;
	}

	if (std::strcmp(argv[1], "check-one") == 0) {
		if (argc < 4) {
			printf("usage:\n"
				"	rocket check\n"
				"	rocket check-one N seed [--inject-bug]\n"
				"	rocket bench [N] [seed] [reps] [--skip-check]\n");
		}

		int N = std::atoi(argv[2]);
		uint32_t seed = static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10));

		if (N < 1) {
			printf("N must be at least 1\n");
			return 1;
		}

		return run_check(version, N, seed, inject_bug) ? 0 : 2;
	}

	if (std::strcmp(argv[1], "bench") == 0) {
		int N = (argc > 2 && argv[2][0] != '-') ? std::atoi(argv[2]) : 10000;
		uint32_t seed =(argc > 3 && argv[3][0] != '-') ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10)) : 12345u;
		int reps = (argc > 4 && argv[4][0] != '-') ? std::atoi(argv[4]) : 20;

		if (N < 1 || reps < 1) {
			printf("N and reps must be at least 1\n");
			return 1;
		}

		return run_bench(version, N, seed, reps, skip_check);
	}

	if (std::strcmp(argv[1], "train") == 0) {
		int N = (argc > 2 && argv[2][0] != '-') ? std::atoi(argv[2]) : 1024;
		uint32_t seed = (argc > 3 && argv[3][0] != '-') ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10)) : 12345u;
		int generations = (argc > 4 && argv[4][0] != '-') ? std::atoi(argv[4]) : 500;

		if (N < 1 || generations < 1) {
			printf("N and generations must be at least 1\n");
			return 1;
		}

		return run_train(N, seed, generations);
	}

	printf("usage:\n"
		"	rocket check\n"
		"	rocket check-one N seed [--inject-bug]\n"
		"	rocket bench [N] [seed] [reps] [--skip-check]\n");
	return 1;
}
