#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include "verify.h"
#include "config.h"
#include "rng.h"
#include "sim.h"
#include "es.h"
#include "kernels.h"

static double relative_l2(const std::vector<double>& a, const std::vector<double>& ref) {
	double num = 0.0;
	double den = 0.0;

	for (size_t i = 0; i < a.size(); i++) {
		double d = a[i] - ref[i];
		num += d * d;
		den += ref[i] * ref[i];
	}

	return std::sqrt(num / den);
}

static double max_abs_diff(const std::vector<double>& a, const std::vector<double>& ref, size_t* where) {
	double worst = 0.0;
	*where = 0;

	for (size_t i = 0; i < a.size(); i++) {
		double d = std::fabs(a[i] - ref[i]);
		if (d > worst) {
			worst = d;
			*where = i;
		}
	}

	return worst;
}

bool check_episodes(const std::vector<float>& weights, const std::vector<float>& gpu_returns, int N, uint32_t seed, uint32_t generation, bool inject_bug) {
	const int E = episodes_per_member;
	const int total = N * E;

	std::vector<double> gpu(total);
	std::vector<double> ref_double(total);
	std::vector<double> ref_float(total);

	for (int i = 0; i < total; i++) {
		gpu[i] = gpu_returns[i];
	}

	const double g = inject_bug ? -gravity : gravity;

	for (int member = 0; member < N; member++) {
		const float* wf = &weights[member * param_count];

		double wd[param_count];
		for (int p = 0; p < param_count; p++) {
			wd[p] = wf[p];
		}

		for (int e = 0; e < E; e++) {
			ref_double[member * E + e] = run_episode<double>(wd, seed, generation, e, default_steps, nullptr, g);
			ref_float[member * E + e] = run_episode<float>(wf, seed, generation, e);
		}
	}

	size_t where = 0;
	double l2 = relative_l2(gpu, ref_double);
	double worst = max_abs_diff(gpu, ref_double, &where);

	double l2_float_vs_double = relative_l2(ref_float, ref_double);
	double l2_gpu_vs_float = relative_l2(gpu, ref_float);

	std::vector<double> gpu_fitness(N);
	std::vector<double> cpu_fitness(N);

	for (int member = 0; member < N; member++) {
		double gpu_sum = 0.0;
		double cpu_sum = 0.0;
		for (int e = 0; e < E; e++) {
			gpu_sum += gpu[member * E + e];
			cpu_sum += ref_double[member * E + e];
		}
		gpu_fitness[member] = gpu_sum / E;
		cpu_fitness[member] = cpu_sum / E;
	}

	std::vector<float> gpu_step(param_count, 0.0f);
	float* d_gpu_step = nullptr;
	float* d_gpu_returns = nullptr;
	cudaMalloc((void**)&d_gpu_step, param_count * sizeof(float));
	cudaMalloc((void**)&d_gpu_returns, total * sizeof(float));

	cudaMemset(d_gpu_step, 0, param_count * sizeof(float));
	cudaMemcpy(d_gpu_returns, gpu_returns.data(), total * sizeof(float), cudaMemcpyHostToDevice);

	launch_es_update(d_gpu_step, d_gpu_returns, N, seed, generation);

	cudaMemcpy(gpu_step.data(), d_gpu_step, param_count * sizeof(float), cudaMemcpyDeviceToHost);
	cudaFree(d_gpu_step);
	cudaFree(d_gpu_returns);

	std::vector<float> cpu_step(param_count, 0.0f);
	update(cpu_step, cpu_fitness, seed, generation);

	double dot = 0.0;
	double mag_gpu = 0.0;
	double mag_cpu = 0.0;

	for (int p = 0; p < param_count; p++) {
		dot += gpu_step[p] * cpu_step[p];
		mag_gpu += gpu_step[p] * gpu_step[p];
		mag_cpu += cpu_step[p] * cpu_step[p];
	}

	double cos_sim = dot / (std::sqrt(mag_gpu) * std::sqrt(mag_cpu));

	bool cos_pass = cos_sim >= 0.99;
	printf("	update cosine sim:			%.6f	(limit 0.99)\n", cos_sim);

	bool pass = (l2 <= tol_episode_rel_l2) && cos_pass;

	printf("N = %d, seed = %u%s\n", N, seed, inject_bug ? " (bug injected into reference)" : "");
	printf("  rel L2, GPU float vs CPU double:	%.3e	(limit %.1e)\n", l2, tol_episode_rel_l2);
	printf("  max abs diff:				%.3e	at member %zu, episode %zu\n", worst, where / E, where % E);
	printf("  [diagnostic] CPU float vs double:	%.3e\n", l2_float_vs_double);
	printf("  [diagnostic] GPU float vs CPU float: %.3e\n", l2_gpu_vs_float);
	printf("  result: %s\n", pass ? "PASS" : "FAIL");

	return pass;
}
