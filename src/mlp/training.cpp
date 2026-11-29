#include "mlp/training.h"

#include <algorithm>

float train_epoch(network& neural_network, std::vector<sample>& samples, float learning_rate, std::mt19937& generator)
{
	if (samples.empty())
		return 0.0f;

	std::shuffle(samples.begin(), samples.end(), generator);

	float total_loss = 0.0f;

	for (const sample& current_sample : samples)
		total_loss += neural_network.train(current_sample.input, current_sample.label, learning_rate);

	return total_loss / samples.size();
}

std::vector<std::vector<int>> confusion_matrix(network& neural_network, const std::vector<sample>& samples, int class_count)
{
	std::vector<std::vector<int>> matrix(class_count, std::vector<int>(class_count, 0));

	for (const sample& current_sample : samples)
		++matrix[current_sample.label][neural_network.predict_class(current_sample.input)];

	return matrix;
}

float accuracy(const std::vector<std::vector<int>>& matrix)
{
	int correct_count = 0;
	int total_count = 0;

	for (size_t expected = 0; expected < matrix.size(); ++expected)
	{
		for (size_t predicted = 0; predicted < matrix[expected].size(); ++predicted)
		{
			total_count += matrix[expected][predicted];

			if (expected == predicted)
				correct_count += matrix[expected][predicted];
		}
	}

	if (total_count == 0)
		return 0.0f;

	return static_cast<float>(correct_count) / total_count;
}
