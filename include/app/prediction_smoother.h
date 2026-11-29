#pragma once

#include <deque>
#include <vector>

class prediction_smoother
{
public:
	explicit prediction_smoother(int window_size);

	std::vector<float> add(const std::vector<float>& probabilities); // average of the last window_size predictions
	void clear();

private:
	int m_window_size;
	std::deque<std::vector<float>> m_history;
};
