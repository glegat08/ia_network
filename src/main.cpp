#include <string>

#include "app/recognition_app.h"
#include "app/training_app.h"

int main(int argument_count, char** arguments)
{
	// train => learns from the fingers dataset, otherwise live recognition
	if (argument_count > 1 && std::string(arguments[1]) == "train")
		return run_training();

	return run_recognition();
}
