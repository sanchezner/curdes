#include <iostream>
#include <vector>
#include <iomanip>

#include "sim.h"
#include "es.h"

int main() {
    constexpr int N = 64;
    constexpr int EPISODES = 32;
    constexpr int GENERATIONS = 500;

    const uint32_t seed = 12345;

    std::vector<float> base(param_count, 0.0f);
    std::vector<float> returns(N * EPISODES);
    std::vector<double> fitness(N);

    std::cout << std::fixed << std::setprecision(4);

    for (int generation = 0; generation < GENERATIONS; ++generation) {
        std::vector<float> weights = build_weights(
            base,
            seed,
            generation,
            N,
            Layout::MemberMajor
        );

        int landed_count = 0;

        for (int member = 0; member < N; ++member) {
            const float* member_weights =
                &weights[member * param_count];

            for (int episode = 0; episode < EPISODES; ++episode) {
                bool landed = false;

                float result = run_episode<float>(
                    member_weights,
                    seed,
                    generation,
                    episode,
                    default_steps,
                    &landed
                );

                returns[member * EPISODES + episode] = result;

                if (landed) {
                    ++landed_count;
                }
            }

            fitness[member] = member_fitness(
                returns.data(),
                member,
                EPISODES
            );
        }

	if (generation % 25 == 0 || generation == GENERATIONS - 1) {
		double mean_fitness = 0.0;

		for (double f : fitness) {
			mean_fitness += f;
		}

		mean_fitness /= N;

		double landing_fraction = static_cast<double>(landed_count) / (N * EPISODES);

		std::cout
			<< "Generation " << std::setw(3) << generation
			<< " | Mean fitness: " << std::setw(9) << mean_fitness
			<< " | Landing fraction: " << landing_fraction
			<< "\n";
	}
        update(base, fitness, seed, generation);
    }

    return 0;
}
