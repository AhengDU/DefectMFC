#pragma once

#include "IDetector.h"

struct WallBlackCandidate
{
    double cx = 0.0;
    double cy = 0.0;

    int x = 0;
    int y = 0;
    int w = 0;
    int h = 0;

    int area = 0;
    double meanGray = 0.0;
    double contrast = 0.0;
    double aspect = 0.0;
};

class WallBlackPointDetector : public IDetector
{
public:
    DetectionResult detect(const ImageContext& ctx, bool debug = false) override;

private:
    cv::Mat normalize8U(const cv::Mat& src);

    cv::Mat chooseTubeComponent(
        const cv::Mat& mask,
        int minArea = 3000
    );

    void calcAxisFromMask(
        const cv::Mat& mask,
        cv::Point2d& center,
        cv::Point2d& axis,
        cv::Point2d& normal,
        double& tMin,
        double& tMax,
        double& coreHalfWidth
    );

    double localContrast(
        const cv::Mat& gray,
        const cv::Mat& searchMask,
        double cx,
        double cy,
        double compMean,
        int outer = 18,
        int inner = 5
    );

    std::vector<WallBlackCandidate> mergeCloseCandidates(
        const std::vector<WallBlackCandidate>& candidates,
        double distTh = 16.0
    );
};
