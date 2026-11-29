#include "dataset/labels.h"

std::string gesture_name(int label)
{
	if (label == 0)
		return "fist";

	if (label == CLASS_COUNT - 1)
		return "open hand";

	if (label == 1)
		return "1 finger";

	return std::to_string(label) + " fingers";
}
