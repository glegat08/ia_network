#include "dataset/fingers_loader.h"

#include <string>

#include <opencv2/geometry.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "dataset/labels.h"
#include "vision/preprocessing.h"

constexpr int FINGERS_BLUR_SIZE = 5;
constexpr double FINGERS_MIN_HAND_AREA = 200.0;

// bright hand on a dark background => white hand on black
static cv::Mat fingers_to_mask(const cv::Mat& gray_image)
{
	cv::Mat blurred_image;
	cv::GaussianBlur(gray_image, blurred_image, cv::Size(FINGERS_BLUR_SIZE, FINGERS_BLUR_SIZE), 0);

	cv::Mat mask;
	cv::threshold(blurred_image, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

	return keep_largest_blob(mask, FINGERS_MIN_HAND_AREA);
}

std::vector<labeled_mask> load_fingers(const std::filesystem::path& directory)
{
	std::vector<labeled_mask> masks;

	if (!std::filesystem::exists(directory))
		return masks;

	for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(directory))
	{
		// name ends with the label
		std::string name = entry.path().stem().string();

		if (entry.path().extension() != ".png" || name.size() < 2)
			continue;

		int label = name[name.size() - 2] - '0';

		if (label < 0 || label >= CLASS_COUNT)
			continue;

		cv::Mat gray_image = cv::imread(entry.path().string(), cv::IMREAD_GRAYSCALE);

		if (gray_image.empty())
			continue;

		cv::Mat hand_mask = fingers_to_mask(gray_image);

		if (cv::countNonZero(hand_mask) == 0)
			continue;

		// cropped to the hand
		masks.push_back(labeled_mask{ hand_mask(cv::boundingRect(hand_mask)).clone(), label });
	}

	return masks;
}

std::vector<sample> to_samples(const std::vector<labeled_mask>& masks)
{
	std::vector<sample> samples;
	samples.reserve(masks.size());

	for (const labeled_mask& current_mask : masks)
		samples.push_back(sample{ to_network_input(normalize_hand(current_mask.hand_mask)), current_mask.label });

	return samples;
}