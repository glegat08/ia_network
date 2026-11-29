#pragma once

enum class activation_type
{
	identity,
	relu
};

float activate(activation_type activation, float sum);
float activation_derivative(activation_type activation, float sum);