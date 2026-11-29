#include "mlp/activation.h"

#include <algorithm>

float activate(activation_type activation, float sum)
{
	if (activation == activation_type::relu)
		return std::max(0.0f, sum);

	return sum;
}

float activation_derivative(activation_type activation, float sum)
{
	if (activation == activation_type::relu)
		return sum > 0.0f ? 1.0f : 0.0f;

	return 1.0f;
}
