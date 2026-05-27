#pragma once

#include "IDetector.h"


class DarkSpotDetector : public IDetector
{
public:
	DetectionResult detect(const ImageContext& ctx, bool debug = false) override;

private:
	double angleDiff(double a, double b);

	void fitBlueAxis(
		const cv::Mat& image,
		cv::Point2f& center,
		cv::Point2f& d,
		cv::Point2f& n,
		double& tBlueMin,
		double& tBlueMax,
		double& r0,
		double& mainAngle
	);

	void detectTubeMask(
		const cv::Mat& image,
		cv::Mat& tubeMask,
		std::vector<cv::Point>& tubePoly
	);

	void buildDefectMask(
		const cv::Mat& image,
		cv::Mat& defectMask,
		cv::Mat& brownMask
	);

	std::vector<DefectSpot> extractDarkSpots(
		const cv::Mat& image,
		const cv::Mat& defectMaskRoi
	);
};
