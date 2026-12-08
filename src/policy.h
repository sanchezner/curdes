#pragma once
#include <cmath>

template <typename T>
__host__ __device__ inline void forward(const T* input, const T* weights, T* thrust) {
	constexpr double pos_scale = 20.0;
	constexpr double vel_scale = 10.0;

	T in[6];
	for (int i = 0; i < 3; i++) {
		in[i] = input[i] / T(pos_scale);
		in[i + 3] = input[i + 3] / T(vel_scale);
	}

	// input -> hidden
	T hid[8];
	for (int j = 0; j < 8; j++) {
		T sum = weights[48 + j];

		for (int i = 0; i < 6; i++) {
			sum += in[i] * weights[j * 6 + i];
		}

		hid[j] = (sum > T(0)) ? sum : T(0);
	}

	// hidden -> output
	T raw[3];
	for (int k = 0; k < 3; k++) {
		T sum = weights[80 + k];

		for (int j = 0; j < 8; j++) {
			sum += hid[j] * weights[56 + k * 8 + j];
		}

		raw[k] = sum;
	}

	T tz = (raw[2] > T(0)) ? raw[2] : T(0);

	constexpr double tan_cone = 0.57735026919;

	T horizontal = sqrt(raw[0] * raw[0] + raw[1] * raw[1]);
	T horizontal_max = tz * T(tan_cone);
	if (horizontal > horizontal_max && horizontal > T(0)) {
		T scale = horizontal_max / horizontal;

		raw[0] *= scale;
		raw[1] *= scale;
	}

	constexpr double thrust_max = 20.0;

	T magnitude = sqrt(raw[0] * raw[0] + raw[1] * raw[1] + tz * tz);
	if (magnitude > T(thrust_max)) {
		T scale = T(thrust_max) / magnitude;

		raw[0] *= scale;
		raw[1] *= scale;
		tz *= scale;
	}

	thrust[0] = raw[0];
	thrust[1] = raw[1];
	thrust[2] = tz;
}
