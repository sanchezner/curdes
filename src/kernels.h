#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "config.h"
#include "es.h"

enum class KernelVersion {
	Baseline,
	Coalesced,
	Tiled,
	Coarsened
};

void launch_baseline(const float* d_weights, float* d_returns, int N, uint32_t seed, uint32_t generation, int steps, cudaStream_t stream = 0);
void launch_coalesced(const float* d_weights, float* d_returns, int N, uint32_t seed, uint32_t generation, int steps);
void launch_tiled(const float* d_weights, float* d_returns, int N, uint32_t seed, uint32_t generation, int steps);
void launch_coarsened(const float* d_weights, float* d_returns, int N, uint32_t seed, uint32_t generation, int steps);
void launch_build_weights(const float* d_base, float* d_weights, int N, uint32_t seed, uint32_t generation, Layout layout);
void launch_es_update(float* d_base, const float* d_returns, int N, uint32_t seed, uint32_t generation);
