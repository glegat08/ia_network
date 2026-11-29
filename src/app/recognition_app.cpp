#include "app/recognition_app.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "app/model_settings.h"
#include "app/prediction_smoother.h"
#include "dataset/labels.h"
#include "mlp/network.h"
#include "vision/camera.h"
#include "vision/hand_region.h"
#include "vision/hand_segmentation.h"
#include "vision/preprocessing.h"

constexpr int CAMERA_INDEX = 0;
constexpr int REGION_SIZE = 250;
constexpr int REGION_MARGIN = 20;
constexpr int PREVIEW_SIZE = 256;
constexpr int TEXT_MARGIN = 20;
constexpr int ESCAPE_KEY = 27;
constexpr int SMOOTHING_FRAME_COUNT = 10;
constexpr float MIN_CONFIDENCE = 0.6f;
constexpr int BAR_WIDTH = 150;
constexpr int BAR_HEIGHT = 18;
constexpr int BAR_SPACING = 6;
constexpr int LABEL_WIDTH = 90;
static void draw_status(cv::Mat& frame, const std::string& text)
{
	cv::putText(frame, text, cv::Point(TEXT_MARGIN, frame.rows - TEXT_MARGIN), cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(0, 0, 255), 2);
}

static void draw_probabilities(cv::Mat& frame, const std::vector<float>& probabilities)
{
	// dark panel behind bars and labels
	int panel_width = BAR_WIDTH + LABEL_WIDTH + 3 * BAR_SPACING;
	int panel_height = CLASS_COUNT * (BAR_HEIGHT + BAR_SPACING) + BAR_SPACING;
	cv::Rect panel(TEXT_MARGIN - BAR_SPACING, TEXT_MARGIN - BAR_SPACING, panel_width, panel_height);

	cv::rectangle(frame, panel, cv::Scalar(30, 30, 30), cv::FILLED);

	for (int label = 0; label < CLASS_COUNT; ++label)
	{
		int top = TEXT_MARGIN + label * (BAR_HEIGHT + BAR_SPACING);
		int length = static_cast<int>(probabilities[label] * BAR_WIDTH);

		cv::rectangle(frame, cv::Rect(TEXT_MARGIN, top, BAR_WIDTH, BAR_HEIGHT), cv::Scalar(80, 80, 80), cv::FILLED);
		cv::rectangle(frame, cv::Rect(TEXT_MARGIN, top, length, BAR_HEIGHT), cv::Scalar(0, 200, 0), cv::FILLED);
		cv::putText(frame, gesture_name(label), cv::Point(TEXT_MARGIN + BAR_WIDTH + BAR_SPACING, top + BAR_HEIGHT - 4), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
	}
}

int run_recognition()
{
	network neural_network({ INPUT_SIZE * INPUT_SIZE, HIDDEN_SIZE, CLASS_COUNT }, MODEL_SEED);

	if (!neural_network.load(MODEL_FILE))
	{
		std::cerr << "cannot load " << MODEL_FILE << ", run \"ia_network train\" first" << std::endl;
		return 1;
	}

	camera webcam(CAMERA_INDEX);

	if (!webcam.is_opened())
	{
		std::cerr << "cannot open camera " << CAMERA_INDEX << std::endl;
		return 1;
	}

	hand_region region(REGION_SIZE, REGION_MARGIN);
	hand_segmenter segmenter;
	prediction_smoother smoother(SMOOTHING_FRAME_COUNT);
	cv::Mat frame;

	while (webcam.read(frame))
	{
		// region without the green frame
		cv::Mat region_image = region.crop(frame).clone();

		cv::Mat hand_mask = segmenter.segment(region_image);
		cv::Mat normalized_hand = normalize_hand(hand_mask);
		bool has_hand = cv::countNonZero(normalized_hand) > 0;

		region.draw(frame);

		// no hand => forgets the previous predictions
		if (!has_hand)
			smoother.clear();

		if (!segmenter.is_ready())
			draw_status(frame, "learning the background, keep the box empty");
		else if (!has_hand)
			draw_status(frame, "no hand");
		else
		{
			std::vector<float> probabilities = smoother.add(neural_network.predict(to_network_input(normalized_hand)));
			int gesture = static_cast<int>(std::max_element(probabilities.begin(), probabilities.end()) - probabilities.begin());

			draw_probabilities(frame, probabilities);
			draw_status(frame, probabilities[gesture] < MIN_CONFIDENCE ? "not sure" : gesture_name(gesture));
		}

		// enlarged network input
		cv::Mat preview;
		cv::resize(normalized_hand, preview, cv::Size(PREVIEW_SIZE, PREVIEW_SIZE), 0, 0, cv::INTER_NEAREST);

		cv::imshow("ia_network", frame);
		cv::imshow("hand mask", hand_mask);
		cv::imshow("network input", preview);

		int key = cv::waitKey(1);

		// escape => quit
		if (key == ESCAPE_KEY)
			break;

		// b => learns the background again
		if (key == 'b' || key == 'B')
		{
			segmenter.reset();
			smoother.clear();
		}
	}

	return 0;
}
