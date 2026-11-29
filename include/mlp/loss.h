#pragma once

#include <vector>

std::vector<float> softmax(const std::vector<float>& scores);
float cross_entropy(const std::vector<float>& probabilities, int label);