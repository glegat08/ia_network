#include "vision/preprocessing.h"

#include <algorithm>

#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>

// cut row = palm center + ratio * palm radius
constexpr double WRIST_CUT_RATIO = 1.2;

cv::Mat keep_largest_blob(const cv::Mat& mask, double min_area)
{
	std::vector<std::vector<cv::Point>> contours;
	cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

	int largest_index = -1;
	double largest_area = min_area;

	for (size_t index = 0; index < contours.size(); ++index)
	{
		double area = cv::contourArea(contours[index]);

		if (area > largest_area)
		{
			largest_area = area;
			largest_index = static_cast<int>(index);
		}
	}

	cv::Mat largest_blob = cv::Mat::zeros(mask.size(), CV_8UC1);

	// no blob big enough => all black
	if (largest_index < 0)
		return largest_blob;

	cv::drawContours(largest_blob, contours, largest_index, cv::Scalar(255), cv::FILLED);

	return largest_blob;
}

cv::Mat remove_wrist(const cv::Mat& hand_mask)
{
	cv::Mat border_distance;
	cv::distanceTransform(hand_mask, border_distance, cv::DIST_L2, cv::DIST_MASK_5);

	// palm center and radius
	double palm_radius = 0.0;
	cv::Point palm_center;
	cv::minMaxLoc(border_distance, nullptr, &palm_radius, nullptr, &palm_center);

	cv::Mat hand_without_wrist = hand_mask.clone();
	int cut_row = palm_center.y + static_cast<int>(palm_radius * WRIST_CUT_RATIO);

	// under the palm => wrist and arm
	if (cut_row < hand_without_wrist.rows)
		hand_without_wrist.rowRange(cut_row, hand_without_wrist.rows).setTo(0);

	return hand_without_wrist;
}

cv::Mat normalize_hand(const cv::Mat& hand_mask)
{
	cv::Mat normalized_hand = cv::Mat::zeros(INPUT_SIZE, INPUT_SIZE, CV_8UC1);
	cv::Mat hand = remove_wrist(hand_mask);

	// empty mask => no hand
	if (cv::countNonZero(hand) == 0)
		return normalized_hand;

	cv::Rect hand_box = cv::boundingRect(hand);

	// hand centered in a square
	int side = std::max(hand_box.width, hand_box.height);
	cv::Mat square = cv::Mat::zeros(side, side, CV_8UC1);
	cv::Rect centered_box((side - hand_box.width) / 2, (side - hand_box.height) / 2, hand_box.width, hand_box.height);

	hand(hand_box).copyTo(square(centered_box));

	cv::resize(square, normalized_hand, normalized_hand.size(), 0, 0, cv::INTER_AREA);

	return normalized_hand;
}

std::vector<float> to_network_input(const cv::Mat& normalized_hand)
{
	std::vector<float> input;
	input.reserve(normalized_hand.total());

	for (int row = 0; row < normalized_hand.rows; ++row)
	{
		for (int column = 0; column < normalized_hand.cols; ++column)
			input.push_back(normalized_hand.at<unsigned char>(row, column) / 255.0f);
	}

	return input;
}
