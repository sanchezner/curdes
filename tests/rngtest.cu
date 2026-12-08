#include <cstdio>
#include "src/rng.h"

int main() {
	float lo = 1.f;
	float hi = -1.f;
	double sum = 0;

	for (uint32_t i = 0; i < 1000000; i++) {
		float u = uniform(1, 0, i, 0);

		if (u < lo) {
			lo = u;
		}

		if (u > hi) {
			hi = u;
		}

		sum += u;
	}

	printf("min %f	max %f	mean %f\n", lo, hi, sum / 1e6);
	printf("same inputs twice: %f %f\n", perturbation(1, 0, 3, 17), perturbation(1, 0, 3, 17));
	printf("pair 3 vs pair 4:  %f %f\n", perturbation(1, 0, 3, 17), perturbation(1, 0, 4, 17));
	printf("seed 1 vs seed 2:  %f %f\n", perturbation(1, 0, 3, 17), perturbation(2, 0, 3, 17));
}
