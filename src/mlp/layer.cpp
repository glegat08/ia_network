#include "mlp/layer.h"

#include <cmath>

layer::layer(int input_count, int output_count, activation_type activation, std::mt19937& generator)
	: m_input_count(input_count)
	, m_output_count(output_count)
	, m_activation(activation)
	, m_weights(input_count * output_count)
	, m_biases(output_count, 0.0f)
	, m_sums(output_count)
	, m_output(output_count)
{
	// initialization
	std::normal_distribution<float> distribution(0.0f, std::sqrt(2.0f / input_count));

	for (float& weight : m_weights)
		weight = distribution(generator);
}

const std::vector<float>& layer::forward(const std::vector<float>& input)
{
	m_input = input;

	for (int output_index = 0; output_index < m_output_count; ++output_index)
	{
		float sum = m_biases[output_index];

		for (int input_index = 0; input_index < m_input_count; ++input_index)
			sum += m_weights[output_index * m_input_count + input_index] * input[input_index];

		m_sums[output_index] = sum;
		m_output[output_index] = activate(m_activation, sum);
	}

	return m_output;
}

std::vector<float> layer::backward(const std::vector<float>& output_gradient, float learning_rate)
{
	std::vector<float> input_gradient(m_input_count, 0.0f);

	for (int output_index = 0; output_index < m_output_count; ++output_index)
	{
		// gradient of the sum, before the activation
		float sum_gradient = output_gradient[output_index] * activation_derivative(m_activation, m_sums[output_index]);

		for (int input_index = 0; input_index < m_input_count; ++input_index)
		{
			float& weight = m_weights[output_index * m_input_count + input_index];

			// before the update => uses the weight of the forward pass
			input_gradient[input_index] += weight * sum_gradient;
			weight -= learning_rate * sum_gradient * m_input[input_index];
		}

		m_biases[output_index] -= learning_rate * sum_gradient;
	}

	return input_gradient;
}

void layer::save(std::ostream& stream) const
{
	stream.write(reinterpret_cast<const char*>(&m_input_count), sizeof(m_input_count));
	stream.write(reinterpret_cast<const char*>(&m_output_count), sizeof(m_output_count));
	stream.write(reinterpret_cast<const char*>(m_weights.data()), m_weights.size() * sizeof(float));
	stream.write(reinterpret_cast<const char*>(m_biases.data()), m_biases.size() * sizeof(float));
}

bool layer::load(std::istream& stream)
{
	int input_count = 0;
	int output_count = 0;

	stream.read(reinterpret_cast<char*>(&input_count), sizeof(input_count));
	stream.read(reinterpret_cast<char*>(&output_count), sizeof(output_count));

	// other sizes => file of another network
	if (!stream || input_count != m_input_count || output_count != m_output_count)
		return false;

	stream.read(reinterpret_cast<char*>(m_weights.data()), m_weights.size() * sizeof(float));
	stream.read(reinterpret_cast<char*>(m_biases.data()), m_biases.size() * sizeof(float));

	return static_cast<bool>(stream);
}
