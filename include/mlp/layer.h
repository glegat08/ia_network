#pragma once

#include <random>
#include <vector>
#include <istream>
#include <ostream>

#include "mlp/activation.h"

class layer
{
public:
	layer(int input_count, int output_count, activation_type activation, std::mt19937& generator);

	const std::vector<float>& forward(const std::vector<float>& input);
	std::vector<float> backward(const std::vector<float>& output_gradient, float learning_rate); // gradient for the previous layer
	void save(std::ostream& stream) const;
	bool load(std::istream& stream);

private:
	int m_input_count;
	int m_output_count;
	activation_type m_activation;

	std::vector<float> m_weights;
	std::vector<float> m_biases;

	// saved by forward for backward
	std::vector<float> m_input;
	std::vector<float> m_sums;
	std::vector<float> m_output;
};