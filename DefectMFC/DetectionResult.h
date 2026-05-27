#pragma once

#include <opencv2/opencv.hpp>
#include<string>
#include<vector>
#include<map>


struct DefectSpot
{
	cv::Rect box;
	cv::Point center;
	double area = 0.0;
	double aspect = 0.0;
};

struct DetectionResult
{
	std::string typeId;
	std::string typeName;

	double score = 0.0;
	bool defect = false;
	bool ok = true;

	std::string message;

	cv::Mat resultImage;
	std::vector<cv::Rect>boxes;
	std::vector<cv::Point> centers;
	std::vector<DefectSpot> spots;

	std::map<std::string, double>metrics;
};