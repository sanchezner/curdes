#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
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

static void sync_streams(const std::vector<cudaStream_t>& streams) {
	for (size_t d = 0; d < streams.size(); d++) {
		cudaSetDevice(static_cast<int>(d));
		cudaStreamSynchronize(streams[d]);
	}
}

static std::vector<float> run_gpu_multi(int num_gpus, const std::vector<float>& weights, int N, uint32_t seed, uint32_t generation) {
	const int total = N  * episodes_per_member;
	std::vector<int> counts(num_gpus);
	std::vector<int> offsets(num_gpus);
	int base_n = N / num_gpus;
	int rem = N % num_gpus;
	for (int d = 0; d < num_gpus; d++) {
		counts[d] = base_n + (d < rem ? 1 : 0);
		offsets[d] = (d == 0) ? 0 : offsets[d - 1] + counts[d - 1];
	}

	std::vector<float*> d_weights(num_gpus, nullptr);
	std::vector<float*> d_returns(num_gpus, nullptr);
	std::vector<cudaStream_t> streams(num_gpus);

	for (int d = 0; d < num_gpus; d++) {
		cudaSetDevice(d);
		cudaStreamCreate(&streams[d]);
		cudaMalloc(&d_weights[d], counts[d] * param_count * sizeof(float));
		size_t ret_bytes = (d == 0 ? total : counts[d] * episodes_per_member) * sizeof(float);
		cudaMalloc(&d_returns[d], ret_bytes);
		cudaMemcpyAsync(d_weights[d], &weights[offsets[d] * param_count], counts[d] * param_count * sizeof(float), cudaMemcpyHostToDevice, streams[d]);
	}

	for (int d = 0; d < num_gpus; d++) {
		cudaSetDevice(d);
		launch_baseline(d_weights[d], d_returns[d], counts[d], seed, generation, default_steps, streams[d]);
	}

	for (int d = 1; d < num_gpus; d++) {
		cudaSetDevice(d);
		cudaStreamSynchronize(streams[d]);
		cudaMemcpyPeerAsync(&d_returns[0][offsets[d] * episodes_per_member], 0, d_returns[d], d, counts[d] * episodes_per_member * sizeof(float), streams[d]);
	}

	for (int d = 0; d < num_gpus; d++) {
		cudaSetDevice(d);
		cudaStreamSynchronize(streams[d]);
	}

	std::vector<float> returns(total);
	cudaSetDevice(0);
	cudaMemcpy(returns.data(), d_returns[0], total * sizeof(float), cudaMemcpyDeviceToHost);

	for (int d = 0; d < num_gpus; d++) {
		cudaSetDevice(d);
		cudaStreamDestroy(streams[d]);
		cudaFree(d_weights[d]);
		cudaFree(d_returns[d]);
	}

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

static int run_bench_multi(int num_gpus, int N, uint32_t seed, int reps, bool skip_check) {
	const uint32_t generation = 0;
	const int warmup = 3;
	const int total = N * episodes_per_member;

	std::vector<float> base = make_check_base(seed);
	std::vector<float> weights = build_weights(base, seed, generation, N, Layout::MemberMajor);

	if (!skip_check) {
		std::vector<float> gpu_returns = run_gpu_multi(num_gpus, weights, N, seed, generation);
		if (!check_episodes(weights, gpu_returns, N, seed, generation, false)) {
			printf("correctness check failed, not timing\n");
		}
	}

	std::vector<int> counts(num_gpus);
	std::vector<int> offsets(num_gpus);
	int base_n = N / num_gpus;
	int rem = N % num_gpus;
	for (int d = 0; d < num_gpus; d++) {
		counts[d] = base_n + (d < rem ? 1 : 0);
		offsets[d] = (d == 0) ? 0 : offsets[d - 1] + counts[d - 1];
	}

	std::vector<float*> d_weights(num_gpus, nullptr);
	std::vector<float*> d_returns(num_gpus, nullptr);
	std::vector<cudaStream_t> streams(num_gpus);

	for (int d = 0; d < num_gpus; d++) {
		cudaSetDevice(d);
		cudaStreamCreate(&streams[d]);
		cudaMalloc(&d_weights[d], counts[d] * param_count * sizeof(float));
		size_t ret_bytes = (d == 0 ? total : counts[d] * episodes_per_member) * sizeof(float);
		cudaMalloc(&d_returns[d], ret_bytes);
		cudaMemcpy(d_weights[d], &weights[offsets[d] * param_count], counts[d] * param_count * sizeof(float), cudaMemcpyHostToDevice);
	}

	for (int i = 0; i < warmup; i++) {
		for (int d = 0; d < num_gpus; d++) {
			cudaSetDevice(d);
			launch_baseline(d_weights[d], d_returns[d], counts[d], seed, generation, default_steps, streams[d]);
		}
		sync_streams(streams);
	}

	std::vector<double> compute_ms(reps);
	std::vector<double> comm_ms(reps);
	std::vector<double> total_ms(reps);

	for (int r = 0; r < reps; r++) {
		auto t0 = std::chrono::steady_clock::now();
		for (int d = 0; d < num_gpus; d++) {
			cudaSetDevice(d);
			launch_baseline(d_weights[d], d_returns[d], counts[d], seed, generation, default_steps, streams[d]);
		}
		sync_streams(streams);
		auto t1 = std::chrono::steady_clock::now();

		for (int d = 1; d < num_gpus; d++) {
			cudaSetDevice(d);
			cudaMemcpyPeerAsync(&d_returns[0][offsets[d] * episodes_per_member], 0, d_returns[d], d, counts[d] * episodes_per_member * sizeof(float), streams[d]);
		}
		sync_streams(streams);
		auto t2 = std::chrono::steady_clock::now();

		compute_ms[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
		comm_ms[r] = std::chrono::duration<double, std::milli>(t2 - t1).count();
		total_ms[r] = std::chrono::duration<double, std::milli>(t2 - t0).count();
	}

	std::sort(compute_ms.begin(), compute_ms.end());
	std::sort(comm_ms.begin(), comm_ms.end());
	std::sort(total_ms.begin(), total_ms.end());

	double med_comp = compute_ms[reps / 2];
	double med_comm = comm_ms[reps / 2];
	double med_total = total_ms[reps / 2];

	printf("multi-gpu (%d GPUS), N = %d (%d episodes), seed = %u, %d timed runs after %d warm-up\n", num_gpus, N, total, seed, reps, warmup);
	printf("	total:	min %.4f ms	median %.4f ms	max %.f ms\n", total_ms.front(), med_total, total_ms.back());
	printf("	comput: median %.4f ms	comm (P2P gather): median %.4f ms (%.1f%% of total)\n", med_comp, med_comm, 100.0 * med_comm / med_total);

	for (int d = 0; d < num_gpus; d++) {
		cudaSetDevice(d);
		cudaStreamDestroy(streams[d]);
		cudaFree(d_weights[d]);
		cudaFree(d_returns[d]);
	}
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

static int run_analysis(int N, uint32_t seed, int reps) {
	const uint32_t generation = 0;
	const int warmup = 3;
	const int total = N * episodes_per_member;

	const size_t copy_bytes = 128ull * 1024 * 1024;
	void* d_src = nullptr;
	void* d_dst = nullptr;
	cudaMalloc(&d_src, copy_bytes);
	cudaMalloc(&d_dst, copy_bytes);
	cudaMemset(d_src, 1, copy_bytes);

	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	for (int i = 0; i < warmup; i++) {
		cudaMemcpy(d_dst, d_src, copy_bytes, cudaMemcpyDeviceToDevice);
	}
	cudaDeviceSynchronize();

	std::vector<float> copy_ms(reps);
	for (int r = 0; r < reps; r++) {
		cudaEventRecord(start);
		cudaMemcpy(d_dst, d_src, copy_bytes, cudaMemcpyDeviceToDevice);
		cudaEventRecord(stop);
		cudaEventSynchronize(stop);
		cudaEventElapsedTime(&copy_ms[r], start, stop);
	}

	std::sort(copy_ms.begin(), copy_ms.end());
	float med_copy_ms = copy_ms[reps / 2];
	double copy_bw_gbs = (2.0 * static_cast<double>(copy_bytes)) / (med_copy_ms * 1e-3) / 1e9;

	printf("L4 D2D copy ceiling (128 MB): median %.4f ms -> %.1f GB/s\n", med_copy_ms, copy_bw_gbs);

	cudaFree(d_src);
	cudaFree(d_dst);

	std::vector<float> base = make_check_base(seed);
	std::vector<float> weights = build_weights(base, seed, generation, N, Layout::MemberMajor);
	std::vector<double> cpu_returns(total);

	auto c0 = std::chrono::steady_clock::now();
	for (int m = 0; m < N; m++) {
		const float* wf = &weights[m * param_count];
		double wd[param_count];

		for (int p = 0; p < param_count; p++) {
			wd[p] = wf[p];
		}

		for (int e = 0; e < episodes_per_member; e++) {
			cpu_returns[m * episodes_per_member + e] = run_episode<double>(wd, seed, generation, e, default_steps);
		}
	}
	auto c1 = std::chrono::steady_clock::now();
	double cpu_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();

	float* d_weights = nullptr;
	float* d_returns = nullptr;
	size_t w_bytes = weights.size() * sizeof(float);
	size_t r_bytes = total * sizeof(float);
	cudaMalloc(&d_weights, w_bytes);
	cudaMalloc(&d_returns, r_bytes);
	std::vector<float> gpu_returns(total);

	for (int i = 0; i < warmup; i++) {
		cudaMemcpy(d_weights, weights.data(), w_bytes, cudaMemcpyHostToDevice);
		launch_baseline(d_weights, d_returns, N, seed, generation, default_steps);
		cudaMemcpy(gpu_returns.data(), d_returns, r_bytes, cudaMemcpyDeviceToHost);
	}
	cudaDeviceSynchronize();

	std::vector<float> e2e_ms(reps);
	std::vector<float> kern_ms(reps);
	for (int r = 0; r < reps; r++) {
		cudaEventRecord(start);
		cudaMemcpy(d_weights, weights.data(), w_bytes, cudaMemcpyHostToDevice);
		launch_baseline(d_weights, d_returns, N, seed, generation, default_steps);
		cudaMemcpy(gpu_returns.data(), d_returns, r_bytes, cudaMemcpyDeviceToHost);
		cudaEventRecord(stop);
		cudaEventSynchronize(stop);
		cudaEventElapsedTime(&e2e_ms[r], start, stop);

		cudaEventRecord(start);
		launch_baseline(d_weights, d_returns, N, seed, generation, default_steps);
		cudaEventRecord(stop);
		cudaEventSynchronize(stop);
		cudaEventElapsedTime(&kern_ms[r], start, stop);
	}
	std::sort(e2e_ms.begin(), e2e_ms.end());
	std::sort(kern_ms.begin(), kern_ms.end());

	float med_e2e = e2e_ms[reps / 2];
	float med_kern = kern_ms[reps / 2];
	float med_pcie = med_e2e - med_kern;

	printf("CPU reference(double), N = %d (%d episodes): %.2f ms\n", N, total, cpu_ms);
	printf("GPU kernel 	median: %.4f ms (speedup vs CPU: %.1fx)\n", med_kern, cpu_ms / med_kern);
	printf("GPU end-to-end 	median: %.4f ms(PCIE H2D and D2H: %.4f ms, %.1f%% of E2E)\n", med_e2e, med_pcie, 100.0f * med_pcie / med_e2e);
	printf("End-to-end speedup vs CPU: %.1fx\n", cpu_ms / med_e2e);

	cudaEventDestroy(start);
	cudaEventDestroy(stop);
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
	int num_gpus = 1;
	KernelVersion version = KernelVersion::Baseline;

	for (int i = 2; i < argc; i++) {
		if (std::strcmp(argv[i], "--inject-bug") == 0) {
			inject_bug = true;
		} else if (std::strcmp(argv[i], "--skip-check") == 0) {
			skip_check = true;
		} else if (std::strcmp(argv[i], "--gpus") == 0 && i + 1 < argc) {
			num_gpus = std::atoi(argv[i + 1]);
			i++;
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

		int available_gpus = 0;
		cudaGetDeviceCount(&available_gpus);

		if (num_gpus > available_gpus) {
			printf("requested %d GPUs, but only got %d available\n", num_gpus, available_gpus);
			return 1;
		}

		if (num_gpus > 1) {
			return run_bench_multi(num_gpus, N, seed, reps, skip_check);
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

	if (std::strcmp(argv[1], "analysis") == 0) {
		int N = (argc > 2 && argv[2][0] != '-') ? std::atoi(argv[2]) : 10240;
		uint32_t seed = (argc > 3 && argv[3][0] != '-') ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10)) : 1u;
		int reps = (argc > 4 && argv[4][0] != '-') ? std::atoi(argv[4]) : 20;
		return run_analysis(N, seed, reps);
	}

	printf("usage:\n"
		"	rocket check\n"
		"	rocket check-one N seed [--inject-bug]\n"
		"	rocket bench [N] [seed] [reps] [--skip-check]\n");
	return 1;
}
