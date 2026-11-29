#include "app/training_app.h"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "app/model_settings.h"
#include "dataset/augmentation.h"
#include "dataset/fingers_loader.h"
#include "dataset/labels.h"
#include "mlp/network.h"
#include "mlp/sample.h"
#include "mlp/training.h"
#include "vision/preprocessing.h"

constexpr const char* FINGERS_TRAIN_DIRECTORY = "external/fingers/train";
constexpr const char* FINGERS_TEST_DIRECTORY = "external/fingers/test";
constexpr int EPOCH_COUNT = 10;
constexpr float LEARNING_RATE = 0.01f;
constexpr unsigned int TEST_AUGMENTATION_SEED = 7;

static void print_confusion_matrix(const std::vector<std::vector<int>>& matrix)
{
	std::cout << std::endl << "augmented test confusion matrix (rows = expected, columns = predicted)" << std::endl << "    ";

	for (int predicted = 0; predicted < CLASS_COUNT; ++predicted)
		std::cout << std::setw(6) << predicted;

	std::cout << std::endl;

	for (int expected = 0; expected < CLASS_COUNT; ++expected)
	{
		std::cout << std::setw(5) << expected;

		for (int predicted = 0; predicted < CLASS_COUNT; ++predicted)
			std::cout << std::setw(6) << matrix[expected][predicted];

		std::cout << std::endl;
	}
}

int run_training()
{
	std::cout << "loading images..." << std::endl;

	std::vector<labeled_mask> train_masks = load_fingers(FINGERS_TRAIN_DIRECTORY);
	std::vector<labeled_mask> test_masks = load_fingers(FINGERS_TEST_DIRECTORY);

	std::cout << "train " << train_masks.size() << " images, test " << test_masks.size() << " images" << std::endl;

	if (train_masks.empty() || test_masks.empty())
	{
		std::cerr << "no images in external/fingers, download kaggle fingers dataset first" << std::endl;
		return 1;
	}

	// test augmented once, the same at every epoch
	std::mt19937 test_generator(TEST_AUGMENTATION_SEED);
	std::vector<sample> test_samples = to_samples(test_masks);
	std::vector<sample> augmented_test_samples = to_augmented_samples(test_masks, test_generator);

	std::mt19937 generator(MODEL_SEED);
	network neural_network({ INPUT_SIZE * INPUT_SIZE, HIDDEN_SIZE, CLASS_COUNT }, MODEL_SEED);

	std::cout << std::endl << "epoch   loss    test  augmented test   time" << std::endl;
	std::cout << std::fixed;

	for (int epoch = 1; epoch <= EPOCH_COUNT; ++epoch)
	{
		std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

		// new random copy of every hand at each epoch
		std::vector<sample> train_samples = to_augmented_samples(train_masks, generator);

		float loss = train_epoch(neural_network, train_samples, LEARNING_RATE, generator);
		float test_accuracy = accuracy(confusion_matrix(neural_network, test_samples, CLASS_COUNT));
		float augmented_test_accuracy = accuracy(confusion_matrix(neural_network, augmented_test_samples, CLASS_COUNT));

		std::chrono::duration<float> duration = std::chrono::steady_clock::now() - start;

		std::cout << std::setw(5) << epoch << std::setw(8) << std::setprecision(3) << loss << std::setprecision(1)
			<< std::setw(7) << test_accuracy * 100.0f << "%" << std::setw(15) << augmented_test_accuracy * 100.0f << "%"
			<< std::setw(6) << duration.count() << "s" << std::endl;
	}

	print_confusion_matrix(confusion_matrix(neural_network, augmented_test_samples, CLASS_COUNT));

	if (!neural_network.save(MODEL_FILE))
	{
		std::cerr << std::endl << "cannot write " << MODEL_FILE << std::endl;
		return 1;
	}

	std::cout << std::endl << "weights saved in " << MODEL_FILE << std::endl;

	return 0;
}
