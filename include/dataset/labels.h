#pragma once

#include <string>

constexpr int CLASS_COUNT = 6; // 0 to 5 raised fingers, 0 = fist, 5 = open hand

std::string gesture_name(int label); // "fist", "1 finger" ... "open hand"
