#include "mlp/network.h"

#include <algorithm>
#include <random>
#include <fstream>

#include "mlp/loss.h"

network::network(const std::vector<int>& layer_sizes, unsigned int seed)
{
	std::mt19937 generator(seed);

	for (size_t index = 1; index < layer_sizes.size(); ++index)
	{
		// last layer => raw scores, softmax comes after
		bool is_last_layer = index == layer_sizes.size() - 1;
		activation_type activation = is_last_layer ? activation_type::identity : activation_type::relu;

		m_layers.emplace_back(layer_sizes[index - 1], layer_sizes[index], activation, generator);
	}
}

std::vector<float> network::predict(const std::vector<float>& input)
{
	std::vector<float> values = input;

	for (layer& current_layer : m_layers)
		values = current_layer.forward(values);

	return softmax(values);
}

int network::predict_class(const std::vector<float>& input)
{
	std::vector<float> probabilities = predict(input);
	auto best_probability = std::max_element(probabilities.begin(), probabilities.end());

	return static_cast<int>(best_probability - probabilities.begin());
}

float network::train(const std::vector<float>& input, int label, float learning_rate)
{
	std::vector<float> probabilities = predict(input);

	// softmax + cross entropy => gradient = probabilities - expected
	std::vector<float> gradient = probabilities;
	gradient[label] -= 1.0f;

	for (int index = static_cast<int>(m_layers.size()) - 1; index >= 0; --index)
		gradient = m_layers[index].backward(gradient, learning_rate);

	return cross_entropy(probabilities, label);
}

bool network::save(const std::filesystem::path& file_path) const
{
	std::ofstream file(file_path, std::ios::binary);

	if (!file)
		return false;

	for (const layer& current_layer : m_layers)
		current_layer.save(file);

	return static_cast<bool>(file);
}

bool network::load(const std::filesystem::path& file_path)
{
	std::ifstream file(file_path, std::ios::binary);

	if (!file)
		return false;

	for (layer& current_layer : m_layers)
	{
		if (!current_layer.load(file))
			return false;
	}

	return true;
}
