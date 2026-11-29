#pragma once

#include <filesystem>
#include <vector>

#include <opencv2/core.hpp>

#include "mlp/sample.h"

struct labeled_mask
{
	cv::Mat hand_mask; // white hand on black, cropped to the hand
	int label;
};

std::vector<labeled_mask> load_fingers(const std::filesystem::path& directory); // fingers images from kaggle, label from the file name
std::vector<sample> to_samples(const std::vector<labeled_mask>& masks); // network inputs, unchanged hands
