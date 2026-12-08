#include "es.h"
#include "rng.h"
#include <cmath>

std::vector<float> build_weights(const std::vector<float>& base, uint32_t seed, uint32_t generation, int N, Layout layout) {
	std::vector<float> weights(N * param_count);

	for (int member = 0; member < N; member++) {
		int pair = member / 2;

		float sign = ((member & 1) == 0) ? 1.0f : -1.0f;

		for (int param = 0; param < param_count; param++) {
			float eps = perturbation(seed, generation, pair, param);

			int index;

			if (layout == Layout::MemberMajor) {
				index = member * param_count + param;
			} else {
				index = param * N + member;
			}

			weights[index] = base[param] + sign * eps;
		}
	}

	return weights;
}

double member_fitness(const float* returns, int member, int episodes) {
	double total = 0.0;

	for (int e = 0; e < episodes; e++) {
		total += returns[member * episodes + e];
	}

	return total / episodes;
}

void update(std::vector<float>& base, const std::vector<double>& fitness, uint32_t seed, uint32_t generation) {
	int N = static_cast<int>(fitness.size());
	int n_pairs = N / 2;

	double mean = 0.0;

	for (double f : fitness) {
		mean += f;
	}

	mean /= N;

	double variance = 0.0f;

	for (double f: fitness) {
		double diff = f - mean;
		variance += diff * diff;
	}

	variance /= N;

	double stddev = sqrt(variance);

	if (stddev < 1e-12) {
		stddev = 1e-12;
	}

	std::vector<double> normalized(N);

	for (int i = 0; i < N; i++) {
		normalized[i] = (fitness[i] - mean) / stddev;
	}

	double scale = es_alpha / (n_pairs * es_sigma * es_sigma);

	for (int param = 0; param < param_count; param++) {
		double gradient = 0.0;

		for (int pair = 0; pair < n_pairs; pair++) {
			int plus = pair * 2;
			int minus = pair * 2 + 1;

			float eps = perturbation(seed, generation, pair, param);

			gradient += eps * (normalized[plus] - normalized[minus]) / 2.0;
		}

		double new_weight = base[param] + scale * gradient;
		base[param] = static_cast<float>(new_weight);
	}
}
