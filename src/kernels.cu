#include "kernels.h"
#include "sim.h"
#include "rng.h"

__global__ void baseline_kernel(const float* weights, float* returns, int N, uint32_t seed, uint32_t generation, int steps) {
	int t = blockIdx.x * blockDim.x + threadIdx.x;
	int num_threads = N * episodes_per_member;

	if (t >= num_threads) {
		return;
	}

	int member = t % N;
	int episode = t / N;

	float w[param_count];
	for (int p = 0; p < param_count; p++) {
		w[p] = weights[member * param_count + p];
	}

	float score = run_episode<float>(w, seed, generation, episode, steps, nullptr);

	returns[member * episodes_per_member + episode] = score;
}

void launch_baseline(const float* d_weights, float* d_returns, int N, uint32_t seed, uint32_t generation, int steps, cudaStream_t stream) {
	int num_threads = N * episodes_per_member;
	int threads_per_block = 128;
	int blocks = (num_threads + threads_per_block - 1) / threads_per_block;

	baseline_kernel<<<blocks, threads_per_block, 0, stream>>>(d_weights, d_returns, N, seed, generation, steps);
}

__global__ void coalesced_kernel(const float* weights, float* returns, int N, uint32_t seed, uint32_t generation, int steps) {
	int t = blockIdx.x * blockDim.x + threadIdx.x;
	int num_threads = N * episodes_per_member;

	if (t >= num_threads) {
		return;
	}

	int member = t % N;
	int episode = t / N;

	float w[param_count];
	for (int p = 0; p < param_count; p++) {
		w[p] = weights[p * N + member]; // now param-major; adjacent threads in a warp now read consecutive 4B floats letting the device coalesce all 32 reads into 128B sectors instead of 1024B sectors
	}

	float score = run_episode<float>(w, seed, generation, episode, steps, nullptr);

	returns[member * episodes_per_member + episode] = score;
}

void launch_coalesced(const float* d_weights, float* d_returns, int N, uint32_t seed, uint32_t generation, int steps) {
	int num_threads = N * episodes_per_member;
	int threads_per_block = 128;
	int blocks = (num_threads + threads_per_block - 1) / threads_per_block;

	coalesced_kernel<<<blocks, threads_per_block>>>(d_weights, d_returns, N, seed, generation, steps);
}

__global__ void tiled_kernel(const float* weights, float* returns, int N, uint32_t seed, uint32_t generation, int steps) {
	constexpr int warps_per_block = 4;
	__shared__ float s_w[warps_per_block][param_count];

	int warp_in_block = threadIdx.x / 32;
	int lane = threadIdx.x % 32;
	int member = blockIdx.x * warps_per_block + warp_in_block;

	if (member >= N) {
		return;
	}

	const float* g_w = &weights[member * param_count];
	for (int p = lane; p < param_count; p += 32 ) {
		s_w[warp_in_block][p] = g_w[p];
	}
	__syncwarp();

	State<float> s = init<float>(seed, generation, lane);
	const float* w = s_w[warp_in_block];

	for (int i = 0; i < steps; i++) {
		step(s, w);
		if (__all_sync(0xFFFFFFFFu, s.landed)) { // waits for all 32 episodes in the warp to have s.landed == true
			break;
		}
	}

	returns[member * episodes_per_member + lane] = returns_from(s);
}

void launch_tiled(const float* d_weights, float* d_returns, int N, uint32_t seed, uint32_t generation, int steps) {
	constexpr int warps_per_block = 4;
	int threads_per_block = warps_per_block * 32;
	int blocks = (N + warps_per_block - 1) / warps_per_block;

	tiled_kernel<<<blocks, threads_per_block>>>(d_weights, d_returns, N, seed, generation, steps);
}

__global__ void coarsened_kernel(const float* weights, float* returns, int N, uint32_t seed, uint32_t generation, int steps) {
	constexpr int C = 4;
	constexpr int ep_groups = episodes_per_member / C;

	int t = blockIdx.x *  blockDim.x + threadIdx.x;
	int num_threads = N * ep_groups;

	if (t >= num_threads) {
		return;
	}

	int member = t % N;
	int ep_start = (t / N) * C;

	float w[param_count];
	for (int p = 0; p < param_count; p++) {
		w[p] = weights[p * N + member];
	}

	unsigned mask = __activemask(); // 0xFFFFFFFFu deadlocked; this ensures only the remaining active lanes participate in the vote

	for (int c = 0; c < C; c++) {
		int episode = ep_start + c;
		State<float> s = init<float>(seed, generation, episode);

		for (int i = 0; i < steps; i++) {
			step(s, w);
			if (__all_sync(mask, s.landed)) {
				break;
			}
		}

		returns[member * episodes_per_member + episode] = returns_from(s);
	}
}

void launch_coarsened(const float* d_weights, float* d_returns, int N, uint32_t seed, uint32_t generation, int steps) {
	const int C = 4;
	int num_threads = N * (episodes_per_member / C);
	int threads_per_block = 128;
	int blocks = (num_threads + threads_per_block - 1) / threads_per_block;

	coarsened_kernel<<<blocks, threads_per_block>>>(d_weights, d_returns, N, seed, generation, steps);
}

__global__ void build_weights_kernel(const float* base, float* weights, int N, uint32_t seed, uint32_t generation, bool param_major) {
	int member = blockIdx.x * blockDim.x + threadIdx.x;

	if (member < N) {
		int pair = member / 2;
		float sign = ((member & 1) == 0) ? 1.0f : -1.0f;

		for (int param = 0; param < param_count; param++) {
			float eps = perturbation(seed, generation, pair, param);

			int idx = param_major ? (param * N + member) : (member * param_count + param);
			weights[idx] = base[param] + sign * eps;
		}
	}
}

void launch_build_weights(const float* d_base, float* d_weights, int N, uint32_t seed, uint32_t generation, Layout layout) {
	int threads = 128;
	int blocks = (N + threads - 1) / threads;
	bool param_major = (layout == Layout::ParamMajor);

	build_weights_kernel<<<blocks, threads>>>(d_base, d_weights, N, seed, generation, param_major);
}

__global__ void compute_fitness_kernel(const float* returns, float* fitness, int N, int episodes) {
	int member = blockIdx.x * blockDim.x + threadIdx.x;

	if (member < N) {
		float sum = 0.0f;
		for (int e = 0; e < episodes; e++) {
			sum += returns[member * episodes + e];
		}

		fitness[member] = sum / episodes;
	}
}

__global__ void compute_stats_kernel(const float* fitness, float* mean_out, float* stddev_out, int N) {
	if (threadIdx.x == 0 && blockIdx.x == 0) {
		double mean = 0.0;
		for (int i = 0; i < N; i++) {
			mean += fitness[i];
		}
		mean /= N;

		double variance = 0.0;
		for (int i = 0; i < N; i++) {
			double diff = fitness[i] - mean;
			variance += diff * diff;
		}
		variance /= N;

		double stddev = sqrt(variance);
		if (stddev < 1e-12) {
			stddev = 1e-12;
		}

		*mean_out = static_cast<float>(mean);
		*stddev_out = static_cast<float>(stddev);
	}
}

__global__ void normalize_fitness_kernel(const float* fitness, float* normalized, const float* mean_ptr, const float* stddev_ptr, int N) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < N) {
		normalized[i] = (fitness[i] - *mean_ptr) / *stddev_ptr;
	}
}

__global__ void es_update_kernel(float* base, const float* normalized, int n_pairs,  uint32_t seed, uint32_t generation) {
	int param = blockIdx.x * blockDim.x + threadIdx.x;

	if (param < param_count) {
		double gradient = 0.0;

		for (int pair = 0; pair < n_pairs; pair++) {
			float eps = perturbation(seed, generation, pair, param);
			gradient += eps * (normalized[pair * 2] - normalized[pair * 2 + 1]) / 2.0;
		}

		double scale = es_alpha / (n_pairs * es_sigma * es_sigma);
		base[param] += static_cast<float>(scale * gradient);
	}
}

void launch_es_update(float* d_base, const float* d_returns, int N, uint32_t seed, uint32_t generation) {
	float* d_fitness;
	float* d_normalized;
	float* d_mean;
	float* d_stddev;

	cudaMalloc(&d_fitness, N * sizeof(float));
	cudaMalloc(&d_normalized, N * sizeof(float));
	cudaMalloc(&d_mean, N * sizeof(float));
	cudaMalloc(&d_stddev, N * sizeof(float));

	int threads = 128;
	int blocks_N = (N + threads - 1) / threads;
	int blocks_param = (param_count + threads - 1) / threads;

	compute_fitness_kernel<<<blocks_N, threads>>>(d_returns, d_fitness, N, episodes_per_member);
	compute_stats_kernel<<<1, 1>>>(d_fitness, d_mean, d_stddev, N);
	normalize_fitness_kernel<<<blocks_N, threads>>>(d_fitness, d_normalized, d_mean, d_stddev, N);
	es_update_kernel<<<blocks_param, threads>>>(d_base, d_normalized, N / 2, seed, generation);

	cudaFree(d_fitness);
	cudaFree(d_normalized);
	cudaFree(d_mean);
	cudaFree(d_stddev);
}
