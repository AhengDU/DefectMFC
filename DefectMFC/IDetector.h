#pragma once

#include  "DetectionResult.h"
#include "ImageContext.h"


class IDetector
{
public:
	virtual ~IDetector() = default;

	virtual DetectionResult detect(const ImageContext& ctx, bool debug = false) = 0;
};
