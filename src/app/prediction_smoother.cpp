#include "app/prediction_smoother.h"

prediction_smoother::prediction_smoother(int window_size)
	: m_window_size(window_size)
{
}

std::vector<float> prediction_smoother::add(const std::vector<float>& probabilities)
{
	m_history.push_back(probabilities);

	// oldest prediction out
	if (static_cast<int>(m_history.size()) > m_window_size)
		m_history.pop_front();

	std::vector<float> average(probabilities.size(), 0.0f);

	for (const std::vector<float>& prediction : m_history)
	{
		for (size_t index = 0; index < average.size(); ++index)
			average[index] += prediction[index];
	}

	for (float& value : average)
		value /= static_cast<float>(m_history.size());

	return average;
}

void prediction_smoother::clear()
{
	m_history.clear();
}
