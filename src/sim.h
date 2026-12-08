#pragma once

#include <cmath>
#include "rng.h"
#include "policy.h"

constexpr double gravity = 9.81;
constexpr double dt = 0.05;
constexpr int default_steps = 250;
constexpr double soft_landing_speed = 2.0;

template <typename T>
struct State {
	T x, y, z;
	T vx, vy, vz;
	T fuel_used;
	T impact_speed;
	bool landed;
};

template <typename T>
__host__ __device__ inline State<T> init(uint32_t seed, uint32_t generation, uint32_t episode) {
	State<T> s;

	T u0 = T(uniform(seed, generation, episode, 0));
	T u1 = T(uniform(seed, generation, episode, 1));
	T u2 = T(uniform(seed, generation, episode, 2));
	T u3 = T(uniform(seed, generation, episode, 3));
	T u4 = T(uniform(seed, generation, episode, 4));
	T u5 = T(uniform(seed, generation, episode, 5));

	s.x = T(-8.0) + u0 * T(16.0);
	s.y = T(-8.0) + u1 * T(16.0);
	s.z = T(8.0) + u2 * T(12.0);

	s.vx = T(-2.0) + u3 * T(4.0);
	s.vy = T(-2.0) + u4 * T(4.0);
	s.vz = T(-2.0) + u5 * T(4.0);

	s.fuel_used = T(0);
	s.impact_speed = T(0);
	s.landed = false;

	return s;
}

template <typename T>
__host__ __device__ inline void step(State<T>& s, const T* weights, T g = T(gravity)) {
	// freeze rocket on land
	if (s.landed) {
		return;
	}

	T input[6] = {s.x, s.y, s.z, s.vx, s.vy, s.vz};

	T thrust[3];

	// evaluate nn and apply constraints
	forward(input, weights, thrust);

	T ax = thrust[0];
	T ay = thrust[1];
	T az = thrust[2] - g;

	// update velocity then position w new velocity (euler-esque :eyes_emoji:)
	s.vx += ax * T(dt);
	s.vy += ay * T(dt);
	s.vz += az * T(dt);

	s.x += s.vx * T(dt);
	s.y += s.vy * T(dt);
	s.z += s.vz * T(dt);

	// fuel usage is proportional to thrust and time
	T thrust_magnitude = sqrt(thrust[0] * thrust[0] + thrust[1] * thrust[1] + thrust[2] * thrust[2]);

	s.fuel_used += thrust_magnitude * T(dt);

	// "landed"
	if (s.z <= T(0) && s.vz < T(0)) {
		s.impact_speed = sqrt(s.vx * s.vx + s.vy * s.vy + s.vz * s.vz);

		s.z = T(0);
		s.vx = T(0);
		s.vy = T(0);
		s.vz = T(0);

		s.landed = true;
	}
}

template <typename T>
__host__ __device__ inline T returns_from(const State<T>& s) {
	T distance = sqrt(s.x * s.x + s.y * s.y + s.z * s.z);
	T speed = s.landed ? s.impact_speed : sqrt(s.vx * s.vx + s.vy * s.vy + s.vz * s.vz);

	T result = -distance - T(0.1) * speed - T(0.01) * s.fuel_used;

	if (s.landed && speed < T(soft_landing_speed)) {
		result += T(10.0);
	}

	if (!s.landed) {
		result -= T(20.0);
	}

	return result;
}


template <typename T>
__host__ __device__ inline T run_episode(const T* weights, uint32_t seed, uint32_t generation, uint32_t episode, int steps = default_steps, bool* soft_landed_out = nullptr, T g = T(gravity), int* landing_step_out = nullptr) {
	State<T> s = init<T>(seed, generation, episode);

	int landed_at = -1;

	for (int i = 0; i < steps; i++) {
		step(s, weights, g);

		if (landing_step_out != nullptr && landed_at < 0 && s.landed) {
			landed_at = i;
		}
	}

	if (landing_step_out != nullptr) {
		*landing_step_out = landed_at;
	}

	if (soft_landed_out != nullptr) {
		*soft_landed_out = s.landed && s.impact_speed < T(soft_landing_speed);
	}

	return returns_from(s);
}
