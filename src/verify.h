#pragma once
#include <cstdint>
#include <vector>

constexpr double tol_episode_rel_l2 = 1e-4;

bool check_episodes(const std::vector<float>& weights, const std::vector<float>& gpu_returns, int N, uint32_t seed, uint32_t generation, bool inject_bug);
