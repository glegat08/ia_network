#include "vision/hand_segmentation.h"

#include <vector>

#include <opencv2/imgproc.hpp>

#include "vision/preprocessing.h"

constexpr int BLUR_SIZE = 5;
constexpr int MORPHOLOGY_SIZE = 5;
constexpr int HAND_MARGIN_SIZE = 15;
constexpr int STARTUP_FRAME_COUNT = 30;
constexpr double BACKGROUND_LEARNING_RATE = 0.02;
constexpr double HAND_LEARNING_RATE = 0.002;
constexpr double FOREGROUND_THRESHOLD = 30.0;
constexpr double MIN_HAND_AREA = 2000.0;

cv::Mat hand_segmenter::segment(const cv::Mat& region_image)
{
	// removes camera noise
	cv::Mat blurred_image;
	cv::GaussianBlur(region_image, blurred_image, cv::Size(BLUR_SIZE, BLUR_SIZE), 0);

	if (!is_ready())
	{
		learn_startup_frame(blurred_image);
		return cv::Mat::zeros(region_image.size(), CV_8UC1);
	}

	cv::Mat hand_mask = find_hand(blurred_image);
	update_background(blurred_image, hand_mask);

	return hand_mask;
}

bool hand_segmenter::is_ready() const
{
	return m_learned_frame_count >= STARTUP_FRAME_COUNT;
}

void hand_segmenter::reset()
{
	m_background.release();
	m_learned_frame_count = 0;
}

void hand_segmenter::learn_startup_frame(const cv::Mat& blurred_image)
{
	// background = average of the startup frames
	if (m_background.empty())
		blurred_image.convertTo(m_background, CV_32FC3);
	else
		cv::accumulateWeighted(blurred_image, m_background, 1.0 / (m_learned_frame_count + 1));

	++m_learned_frame_count;
}

cv::Mat hand_segmenter::find_hand(const cv::Mat& blurred_image) const
{
	cv::Mat background_image;
	m_background.convertTo(background_image, CV_8UC3);

	cv::Mat difference;
	cv::absdiff(blurred_image, background_image, difference);

	// biggest difference among blue, green and red
	std::vector<cv::Mat> channel_differences;
	cv::split(difference, channel_differences);

	cv::Mat max_difference = cv::max(cv::max(channel_differences[0], channel_differences[1]), channel_differences[2]);

	// differs from the background => hand
	cv::Mat hand_mask;
	cv::threshold(max_difference, hand_mask, FOREGROUND_THRESHOLD, 255, cv::THRESH_BINARY);

	// removes small spots and fills small holes
	cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(MORPHOLOGY_SIZE, MORPHOLOGY_SIZE));
	cv::morphologyEx(hand_mask, hand_mask, cv::MORPH_OPEN, kernel);
	cv::morphologyEx(hand_mask, hand_mask, cv::MORPH_CLOSE, kernel);

	// biggest area => the hand
	return keep_largest_blob(hand_mask, MIN_HAND_AREA);
}

void hand_segmenter::update_background(const cv::Mat& blurred_image, const cv::Mat& hand_mask)
{
	// hand with its border
	cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(HAND_MARGIN_SIZE, HAND_MARGIN_SIZE));
	cv::Mat hand_area;
	cv::dilate(hand_mask, hand_area, kernel);

	cv::Mat background_area;
	cv::bitwise_not(hand_area, background_area);

	cv::accumulateWeighted(blurred_image, m_background, BACKGROUND_LEARNING_RATE, background_area);
	cv::accumulateWeighted(blurred_image, m_background, HAND_LEARNING_RATE, hand_area);
}
