#pragma once

#include "IDetector.h"

struct ForeignCandidate
{
    std::vector<cv::Point> contour;

    double theta = 0.0;
    double aspect = 0.0;
    double score = 0.0;
};

struct ForeignInfo
{
    bool valid = false;

    cv::Point center;
    cv::Rect bbox;

    double theta = 0.0;
    double aspect = 0.0;
    double score = 0.0;
};

class ForeignObjectDetector : public IDetector
{
public:
    DetectionResult detect(const ImageContext& ctx, bool debug = false) override;

private:
    cv::Mat normalizeU8(const cv::Mat& src);

    double rectTheta(const cv::RotatedRect& rect);

    bool angleOk(double theta);

    cv::Mat makeLineKernel(
        int size,
        double angleDeg,
        int width = 1,
        bool zeroMean = true
    );

    cv::Mat lineResponse(
        const cv::Mat& srcU8,
        const std::vector<int>& angles,
        const std::vector<int>& sizes
    );

    void locateTubeRoi(
        const cv::Mat& image,
        cv::Rect& roiRect,
        cv::Mat& blueMask,
        cv::Mat& roiVis
    );

    void buildColorFeature(
        const cv::Mat& roi,
        cv::Mat& colorWork
    );

    std::vector<ForeignCandidate> extractCandidates(
        const cv::Mat& roi,
        const cv::Mat& colorWork
    );

    std::map<std::string, double> analyzeBBoxColor(
        const cv::Mat& image,
        const cv::Rect& box
    );


    DetectionResult drawResult(
        const cv::Mat& image,
        const cv::Point& roiOffset,
        const ForeignCandidate& candidate
    );
};
