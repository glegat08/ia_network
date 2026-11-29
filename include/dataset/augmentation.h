#pragma once

#include <random>
#include <vector>

#include <opencv2/core.hpp>

#include "dataset/fingers_loader.h"
#include "mlp/sample.h"

cv::Mat augment_mask(const cv::Mat& hand_mask, std::mt19937& generator); // random rotation, stretch and thinner or thicker border
std::vector<sample> to_augmented_samples(const std::vector<labeled_mask>& masks, std::mt19937& generator); // new random copy of every hand
