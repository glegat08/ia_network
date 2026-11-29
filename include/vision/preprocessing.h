#pragma once

#include <vector>

#include <opencv2/core.hpp>

constexpr int INPUT_SIZE = 32;

cv::Mat keep_largest_blob(const cv::Mat& mask, double min_area); // filled, all black if none bigger than min_area
cv::Mat remove_wrist(const cv::Mat& hand_mask); // cuts under the palm, fingers up
cv::Mat normalize_hand(const cv::Mat& hand_mask); // INPUT_SIZE x INPUT_SIZE, hand centered, no wrist
std::vector<float> to_network_input(const cv::Mat& normalized_hand); // INPUT_SIZE * INPUT_SIZE values in [0, 1]
