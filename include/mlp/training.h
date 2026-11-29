#pragma once

#include <random>
#include <vector>

#include "mlp/network.h"
#include "mlp/sample.h"

float train_epoch(network& neural_network, std::vector<sample>& samples, float learning_rate, std::mt19937& generator); // shuffles samples, returns the mean loss
std::vector<std::vector<int>> confusion_matrix(network& neural_network, const std::vector<sample>& samples, int class_count); // [expected][predicted]
float accuracy(const std::vector<std::vector<int>>& matrix); // in [0, 1]
