#pragma once

#include "DetectionResult.h"

#include <map>
#include <string>

class DefectEngine
{
public:
    DetectionResult detectImage(
        const std::string& imagePath,
        const std::string& forceType = ""
    );

private:
    DetectionResult buildNormalResult(
        const cv::Mat& image
    );

    DetectionResult buildUnknownResult(
        const cv::Mat& image,
        const DetectionResult& bestOriginal
    );
};
