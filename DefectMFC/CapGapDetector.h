#pragma once

#include "IDetector.h"


struct LowerCurve
{
    bool valid = false;

    int degree = 0;
    double xCenter = 0.0;
    double xScale = 1.0;
    double yCenter = 0.0;

    std::vector<double> coef;

    std::vector<cv::Point> points;
    std::vector<cv::Point> rawPoints;
    std::vector<cv::Point> curvePoints;
};

struct UpperInfo
{
    bool valid = false;

    double score = 0.0;
    int fullY = 0;
    int localR = 0;
    int gap = 0;

    double blueDelta = 0.0;
    double blueAboveMean = 0.0;
    double blueBelowMean = 0.0;

    double weakAboveRatio = 0.0;
    double weakBelowRatio = 0.0;
    double weakDelta = 0.0;

    double coverage = 0.0;
    double edgeScore = 0.0;
    double rowCount = 0.0;
};

class CapGapDetector : public IDetector
{
public:
    DetectionResult detect(const ImageContext& ctx, bool debug = false) override;

private:
    cv::Mat cleanMask(const cv::Mat& mask, int ksize = 5);

    bool longestRun(
        const std::vector<int>& cols,
        int& runStart,
        int& runEnd
    );

    int findFirstStableRow(
        const std::vector<int>& proj,
        int startY,
        int threshold,
        int stableLen = 15
    );

    bool getTightTubeXRange(
        const cv::Mat& mask,
        int yStart,
        int yEnd,
        int& x1,
        int& x2
    );

    bool estimateLowerBoundary(
        const cv::Mat& strictBlueMask,
        const cv::Mat& strongBlueMask,
        int x1,
        int x2,
        int yStart,
        int yEnd,
        int& lowerY,
        std::vector<cv::Point>& lowerPoints
    );

    LowerCurve fitCurveFromLowerPoints(
        const std::vector<cv::Point>& lowerPoints,
        int x1,
        int x2
    );

    void drawCurve(
        cv::Mat& image,
        const LowerCurve& curve,
        const cv::Scalar& color,
        int thickness
    );

    bool estimateUpperEdgeY(
        const cv::Mat& edgeUpper,
        const cv::Mat& blueScore,
        const cv::Mat& weakBlueMask,
        int x1,
        int x2,
        int lowerLineY,
        double scale,
        int& upperEdgeY,
        std::vector<cv::Point>& upperPoints,
        UpperInfo& upperInfo
    );

    bool buildRedRectByCurveEndpoints(
        int upperEdgeY,
        const LowerCurve& lowerCurve,
        double scale,
        int imgH,
        int imgW,
        cv::Rect& redBox,
        int& gap,
        int& lowerLineY
    );

    bool decideDefect(
        int gap,
        int gapThreshold,
        const UpperInfo& upperInfo,
        std::string& reason
    );
};
