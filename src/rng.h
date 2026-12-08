#pragma once
#include <cstdint>
#include "config.h"

__host__ __device__ inline uint32_t mix(uint32_t x) {
	x ^= x >> 16;
	x *= 0x7feb352du;
	x ^= x >> 15;
	x *= 0x846ca68bu;
	x ^= x >> 16;
	return x;
}

__host__ __device__ inline uint32_t hash5(uint32_t seed, uint32_t generation, uint32_t a, uint32_t b, uint32_t stream) {
	uint32_t h = seed * 0x9E3779B1u + generation * 0x85EBCA77u + a * 0xC2B2AE3Du + b * 0x27D4EB2Fu + stream * 0x165667B1u;
	return mix(h);
}

__host__ __device__ inline float to_unit(uint32_t h) {
	return (h >> 8) * (1.0f / 16777216.0f);
}

__host__ __device__ inline float perturbation(uint32_t seed, uint32_t generation, uint32_t pair, uint32_t index) {
	float u = to_unit(hash5(seed, generation, pair, index, 1u));
	return (u * 2.0f - 1.0f) * es_sigma;
}

__host__ __device__ inline float uniform(uint32_t seed, uint32_t generation, uint32_t episode, uint32_t channel) {
	return to_unit(hash5(seed, generation, episode, channel, 2u));
}
