#pragma once

#include <string>
#include <opencv2/opencv.hpp>

struct ImageContext
{
	std::string imagePath;
	cv::Mat image;
	cv::Mat gray;

};
