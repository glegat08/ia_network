#include "mlp/loss.h"

#include <algorithm>
#include <cmath>

constexpr float LOG_EPSILON = 1e-7f;

std::vector<float> softmax(const std::vector<float>& scores)
{
	// minus the max => exp never overflows
	float max_score = *std::max_element(scores.begin(), scores.end());

	std::vector<float> probabilities(scores.size());
	float total = 0.0f;

	for (size_t index = 0; index < scores.size(); ++index)
	{
		probabilities[index] = std::exp(scores[index] - max_score);
		total += probabilities[index];
	}

	for (float& probability : probabilities)
		probability /= total;

	return probabilities;
}

float cross_entropy(const std::vector<float>& probabilities, int label)
{
	return -std::log(probabilities[label] + LOG_EPSILON);
}
