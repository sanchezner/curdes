#pragma once
#include <cstdint>
#include <vector>
#include "config.h"

enum class Layout {
	MemberMajor,
	ParamMajor
};

std::vector<float> build_weights(const std::vector<float>& base, uint32_t seed, uint32_t generation, int N, Layout layout);

double member_fitness(const float* returns, int member, int episodes = episodes_per_member);

void update(std::vector<float>& base, const std::vector<double>& fitness, uint32_t seed, uint32_t generation);
