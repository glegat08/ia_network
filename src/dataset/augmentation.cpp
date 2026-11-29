#include "dataset/augmentation.h"

#include <algorithm>

#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>

#include "vision/preprocessing.h"

constexpr double MAX_ROTATION_DEGREES = 20.0;
constexpr double MAX_STRETCH = 0.15; // width and height scaled in [0.85, 1.15]
constexpr int BORDER_CHANGE_SIZE = 3;
constexpr double PADDING_RATIO = 0.5;

cv::Mat augment_mask(const cv::Mat& hand_mask, std::mt19937& generator)
{
	std::uniform_real_distribution<double> rotation_distribution(-MAX_ROTATION_DEGREES, MAX_ROTATION_DEGREES);
	std::uniform_real_distribution<double> stretch_distribution(1.0 - MAX_STRETCH, 1.0 + MAX_STRETCH);
	std::uniform_int_distribution<int> border_distribution(-1, 1); // -1 => thinner, 0 => same, 1 => thicker

	// black margin around the hand
	int padding = static_cast<int>(std::max(hand_mask.rows, hand_mask.cols) * PADDING_RATIO);
	cv::Mat padded_mask;
	cv::copyMakeBorder(hand_mask, padded_mask, padding, padding, padding, padding, cv::BORDER_CONSTANT, cv::Scalar(0));

	cv::Point2f center(padded_mask.cols / 2.0f, padded_mask.rows / 2.0f);
	cv::Mat rotation = cv::getRotationMatrix2D(center, rotation_distribution(generator), 1.0);

	cv::Mat rotated_mask;
	cv::warpAffine(padded_mask, rotated_mask, rotation, padded_mask.size(), cv::INTER_LINEAR);

	cv::Mat stretched_mask;
	cv::resize(rotated_mask, stretched_mask, cv::Size(), stretch_distribution(generator), stretch_distribution(generator), cv::INTER_LINEAR);

	// back to black and white
	cv::Mat augmented_mask;
	cv::threshold(stretched_mask, augmented_mask, 127, 255, cv::THRESH_BINARY);

	cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(BORDER_CHANGE_SIZE, BORDER_CHANGE_SIZE));
	int border_change = border_distribution(generator);

	if (border_change < 0)
		cv::erode(augmented_mask, augmented_mask, kernel);
	else if (border_change > 0)
		cv::dilate(augmented_mask, augmented_mask, kernel);

	return augmented_mask;
}

std::vector<sample> to_augmented_samples(const std::vector<labeled_mask>& masks, std::mt19937& generator)
{
	std::vector<sample> samples;
	samples.reserve(masks.size());

	for (const labeled_mask& current_mask : masks)
		samples.push_back(sample{ to_network_input(normalize_hand(augment_mask(current_mask.hand_mask, generator))), current_mask.label });

	return samples;
}
