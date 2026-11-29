#pragma once

#include <vector>
#include <filesystem>

#include "mlp/layer.h"

class network
{
public:
	network(const std::vector<int>& layer_sizes, unsigned int seed); // ex {2, 16, 2}

	std::vector<float> predict(const std::vector<float>& input); // one probability per class
	int predict_class(const std::vector<float>& input);
	float train(const std::vector<float>& input, int label, float learning_rate); // return the loss
	bool save(const std::filesystem::path& file_path) const;
	bool load(const std::filesystem::path& file_path); // false if missing or made for other layer sizes

private:
	std::vector<layer> m_layers;
};