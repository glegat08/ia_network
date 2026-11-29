#pragma once

#include <opencv2/core.hpp>

class hand_segmenter
{
public:
	cv::Mat segment(const cv::Mat& region_image); // white hand on black, all black while learning or if no hand
	bool is_ready() const; // background learned
	void reset(); // learns the background again

private:
	void learn_startup_frame(const cv::Mat& blurred_image);
	cv::Mat find_hand(const cv::Mat& blurred_image) const;
	void update_background(const cv::Mat& blurred_image, const cv::Mat& hand_mask);

	cv::Mat m_background; // float average of the region without the hand
	int m_learned_frame_count = 0;
};
