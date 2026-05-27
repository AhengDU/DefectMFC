#include "pch.h"
#include "CapGapDetector.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <string>


namespace
{
    const int GAP_THRESHOLD_BASE = 20;

    const bool DRAW_BOX_WHEN_OK = true;

    const int EDGE_ROI_UP_BASE = 100;
    const int EDGE_ROI_DOWN_BASE = 50;

    const int UPPER_EDGE_MIN_GAP_BASE = 40;
    const int UPPER_EDGE_MAX_GAP_BASE = 90;

    const int LOWER_CURVE_DEGREE = 2;

    const bool DISCARD_CENTER_POINTS = true;
    const double CENTER_DISCARD_RATIO = 0.35;

    const int CURVE_SAMPLE_COUNT = 80;

    const double UPPER_BLUE_DELTA_THRESHOLD = 5.0;
    const double UPPER_COVERAGE_THRESHOLD = 0.45;
    const double UPPER_WEAK_BELOW_RATIO_MIN = 0.20;
}

cv::Mat CapGapDetector::cleanMask(const cv::Mat& mask, int ksize)
{
    cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE,
        cv::Size(ksize, ksize)
    );

    cv::Mat opened;
    cv::morphologyEx(
        mask,
        opened,
        cv::MORPH_OPEN,
        kernel,
        cv::Point(-1, -1),
        1
    );

    cv::Mat closed;
    cv::morphologyEx(
        opened,
        closed,
        cv::MORPH_CLOSE,
        kernel,
        cv::Point(-1, -1),
        1
    );

    return closed;
}

bool CapGapDetector::longestRun(
    const std::vector<int>& cols,
    int& runStart,
    int& runEnd
)
{
    if (cols.empty())
    {
        return false;
    }

    int bestStart = cols[0];
    int bestEnd = cols[0];

    int currentStart = cols[0];
    int currentEnd = cols[0];

    for (size_t i = 1; i < cols.size(); ++i)
    {
        int c = cols[i];

        if (c == currentEnd + 1)
        {
            currentEnd = c;
        }
        else
        {
            if (currentEnd - currentStart > bestEnd - bestStart)
            {
                bestStart = currentStart;
                bestEnd = currentEnd;
            }

            currentStart = c;
            currentEnd = c;
        }
    }

    if (currentEnd - currentStart > bestEnd - bestStart)
    {
        bestStart = currentStart;
        bestEnd = currentEnd;
    }

    runStart = bestStart;
    runEnd = bestEnd;

    return true;
}

int CapGapDetector::findFirstStableRow(
    const std::vector<int>& proj,
    int startY,
    int threshold,
    int stableLen
)
{
    int h = static_cast<int>(proj.size());

    for (int y = startY; y < h - stableLen; ++y)
    {
        double sum = 0.0;

        for (int k = 0; k < stableLen; ++k)
        {
            sum += proj[y + k];
        }

        double meanValue = sum / stableLen;

        if (meanValue > threshold)
        {
            return y;
        }
    }

    return -1;
}

bool CapGapDetector::getTightTubeXRange(
    const cv::Mat& mask,
    int yStart,
    int yEnd,
    int& x1,
    int& x2
)
{
    int h = mask.rows;
    int w = mask.cols;

    yStart = std::max(0, yStart);
    yEnd = std::min(h, yEnd);

    if (yStart >= yEnd)
    {
        return false;
    }

    cv::Mat roi = mask(cv::Range(yStart, yEnd), cv::Range::all());

    std::vector<int> colSum(w, 0);

    for (int x = 0; x < w; ++x)
    {
        colSum[x] = cv::countNonZero(roi.col(x));
    }

    int threshold = std::max(3, (yEnd - yStart) / 12);

    std::vector<int> cols;

    for (int x = 0; x < w; ++x)
    {
        if (colSum[x] > threshold)
        {
            cols.push_back(x);
        }
    }

    return longestRun(cols, x1, x2);
}

bool CapGapDetector::estimateLowerBoundary(
    const cv::Mat& strictBlueMask,
    const cv::Mat& strongBlueMask,
    int x1,
    int x2,
    int yStart,
    int yEnd,
    int& lowerY,
    std::vector<cv::Point>& lowerPoints
)
{
    auto scan = [](
        const cv::Mat& mask,
        int x1,
        int x2,
        int yStart,
        int yEnd,
        int& outLowerY,
        std::vector<cv::Point>& outPoints
        ) -> bool
        {
            int h = mask.rows;
            int w = mask.cols;

            int xx1 = std::max(0, x1);
            int xx2 = std::min(w - 1, x2);
            int yy1 = std::max(0, yStart);
            int yy2 = std::min(h - 1, yEnd);

            outPoints.clear();

            if (xx2 <= xx1 || yy2 <= yy1)
            {
                return false;
            }

            for (int x = xx1; x <= xx2; ++x)
            {
                for (int y = yy1; y <= yy2; ++y)
                {
                    if (mask.at<uchar>(y, x) > 0)
                    {
                        outPoints.push_back(cv::Point(x, y));
                        break;
                    }
                }
            }

            int need = std::max(5, static_cast<int>(0.25 * (xx2 - xx1 + 1)));

            if (static_cast<int>(outPoints.size()) < need)
            {
                return false;
            }

            std::vector<int> ys;
            ys.reserve(outPoints.size());

            for (const auto& p : outPoints)
            {
                ys.push_back(p.y);
            }

            std::sort(ys.begin(), ys.end());

            auto percentileInt = [](const std::vector<int>& values, double pct) -> int
                {
                    if (values.empty())
                    {
                        return 0;
                    }

                    double pos = (pct / 100.0) * (values.size() - 1);
                    int idx0 = static_cast<int>(std::floor(pos));
                    int idx1 = static_cast<int>(std::ceil(pos));

                    if (idx0 == idx1)
                    {
                        return values[idx0];
                    }

                    double weight = pos - idx0;
                    double value = values[idx0] * (1.0 - weight) + values[idx1] * weight;

                    return static_cast<int>(value);
                };

            outLowerY = percentileInt(ys, 80.0);

            return true;
        };

    if (scan(
        strictBlueMask,
        x1,
        x2,
        yStart,
        yEnd,
        lowerY,
        lowerPoints
    ))
    {
        return true;
    }

    return scan(
        strongBlueMask,
        x1,
        x2,
        yStart,
        yEnd,
        lowerY,
        lowerPoints
    );
}

LowerCurve CapGapDetector::fitCurveFromLowerPoints(
    const std::vector<cv::Point>& lowerPoints,
    int x1,
    int x2
)
{
    LowerCurve curve;

    if (lowerPoints.size() < 5)
    {
        return curve;
    }

    std::vector<cv::Point2f> pts;

    for (const auto& p : lowerPoints)
    {
        if (p.x >= x1 && p.x <= x2)
        {
            pts.push_back(cv::Point2f(
                static_cast<float>(p.x),
                static_cast<float>(p.y)
            ));
        }
    }

    if (pts.size() < 5)
    {
        return curve;
    }

    std::vector<double> ys;
    ys.reserve(pts.size());

    for (const auto& p : pts)
    {
        ys.push_back(p.y);
    }

    std::sort(ys.begin(), ys.end());

    auto percentile = [](const std::vector<double>& values, double pct) -> double
        {
            if (values.empty())
            {
                return 0.0;
            }

            double pos = (pct / 100.0) * (values.size() - 1);
            int idx0 = static_cast<int>(std::floor(pos));
            int idx1 = static_cast<int>(std::ceil(pos));

            if (idx0 == idx1)
            {
                return values[idx0];
            }

            double weight = pos - idx0;
            return values[idx0] * (1.0 - weight) + values[idx1] * weight;
        };

    double yLow = percentile(ys, 8.0);
    double yHigh = percentile(ys, 92.0);

    std::vector<cv::Point2f> filteredPts;

    for (const auto& p : pts)
    {
        if (p.y >= yLow && p.y <= yHigh)
        {
            filteredPts.push_back(p);
        }
    }

    if (filteredPts.size() < 5)
    {
        return curve;
    }

    std::vector<cv::Point2f> rawPts = filteredPts;

    if (DISCARD_CENTER_POINTS)
    {
        double centerX = (x1 + x2) / 2.0;
        double totalW = std::max(1.0, static_cast<double>(x2 - x1));
        double discardHalfW = totalW * CENTER_DISCARD_RATIO / 2.0;

        std::vector<cv::Point2f> ptsKeep;

        for (const auto& p : filteredPts)
        {
            if (std::abs(p.x - centerX) > discardHalfW)
            {
                ptsKeep.push_back(p);
            }
        }

        int minKeep = std::max(
            6,
            static_cast<int>(0.35 * filteredPts.size())
        );

        if (static_cast<int>(ptsKeep.size()) >= minKeep)
        {
            filteredPts = ptsKeep;
        }
    }

    if (filteredPts.size() < 5)
    {
        filteredPts = rawPts;
    }

    double xCenter = (x1 + x2) / 2.0;
    double xScale = std::max(1.0, (x2 - x1) / 2.0);

    int degree = LOWER_CURVE_DEGREE;

    if (filteredPts.size() < 8)
    {
        degree = 1;
    }

    cv::Mat A(
        static_cast<int>(filteredPts.size()),
        degree + 1,
        CV_64F
    );

    cv::Mat B(
        static_cast<int>(filteredPts.size()),
        1,
        CV_64F
    );

    for (int i = 0; i < static_cast<int>(filteredPts.size()); ++i)
    {
        double xNorm = (filteredPts[i].x - xCenter) / xScale;

        for (int j = 0; j <= degree; ++j)
        {
            A.at<double>(i, j) = std::pow(xNorm, degree - j);
        }

        B.at<double>(i, 0) = filteredPts[i].y;
    }

    cv::Mat coefMat;

    bool ok = cv::solve(
        A,
        B,
        coefMat,
        cv::DECOMP_SVD
    );

    if (!ok)
    {
        return curve;
    }

    std::vector<double> coef;

    for (int i = 0; i < coefMat.rows; ++i)
    {
        coef.push_back(coefMat.at<double>(i, 0));
    }

    auto polyval = [](const std::vector<double>& coef, double x) -> double
        {
            double y = 0.0;

            for (double c : coef)
            {
                y = y * x + c;
            }

            return y;
        };

    std::vector<cv::Point> curvePoints;

    for (int i = 0; i < CURVE_SAMPLE_COUNT; ++i)
    {
        double alpha = 0.0;

        if (CURVE_SAMPLE_COUNT > 1)
        {
            alpha = static_cast<double>(i) / (CURVE_SAMPLE_COUNT - 1);
        }

        double px = x1 + alpha * (x2 - x1);
        double xNorm = (px - xCenter) / xScale;
        double py = polyval(coef, xNorm);

        curvePoints.push_back(cv::Point(
            static_cast<int>(px),
            static_cast<int>(py)
        ));
    }

    if (curvePoints.size() < 2)
    {
        return curve;
    }

    curve.valid = true;
    curve.degree = degree;
    curve.xCenter = xCenter;
    curve.xScale = xScale;
    curve.yCenter = polyval(coef, 0.0);
    curve.coef = coef;
    curve.curvePoints = curvePoints;

    for (const auto& p : filteredPts)
    {
        curve.points.push_back(cv::Point(
            static_cast<int>(p.x),
            static_cast<int>(p.y)
        ));
    }

    for (const auto& p : rawPts)
    {
        curve.rawPoints.push_back(cv::Point(
            static_cast<int>(p.x),
            static_cast<int>(p.y)
        ));
    }

    return curve;
}

void CapGapDetector::drawCurve(
    cv::Mat& image,
    const LowerCurve& curve,
    const cv::Scalar& color,
    int thickness
)
{
    if (!curve.valid || curve.curvePoints.size() < 2)
    {
        return;
    }

    std::vector<cv::Point> pts;

    int h = image.rows;
    int w = image.cols;

    for (const auto& p : curve.curvePoints)
    {
        int x = std::max(0, std::min(w - 1, p.x));
        int y = std::max(0, std::min(h - 1, p.y));

        pts.push_back(cv::Point(x, y));
    }

    cv::polylines(
        image,
        pts,
        false,
        color,
        thickness,
        cv::LINE_AA
    );
}

bool CapGapDetector::estimateUpperEdgeY(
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
)
{
    int h = edgeUpper.rows;
    int w = edgeUpper.cols;

    x1 = std::max(0, x1);
    x2 = std::min(w - 1, x2);

    if (x2 <= x1)
    {
        return false;
    }

    int minGap = std::max(8, static_cast<int>(UPPER_EDGE_MIN_GAP_BASE * scale));
    int maxGap = std::max(25, static_cast<int>(UPPER_EDGE_MAX_GAP_BASE * scale));

    int y1 = std::max(0, lowerLineY - maxGap);
    int y2 = std::min(h - 1, lowerLineY - minGap);

    if (y2 <= y1)
    {
        return false;
    }

    cv::Mat band = edgeUpper(cv::Range(y1, y2 + 1), cv::Range(x1, x2 + 1));

    std::vector<float> validValues;

    for (int y = 0; y < band.rows; ++y)
    {
        for (int x = 0; x < band.cols; ++x)
        {
            float v = band.at<float>(y, x);
            if (v > 0)
            {
                validValues.push_back(v);
            }
        }
    }

    if (validValues.size() < 15)
    {
        return false;
    }

    std::sort(validValues.begin(), validValues.end());

    auto percentileFloat = [](const std::vector<float>& values, double pct) -> float
        {
            if (values.empty())
            {
                return 0.0f;
            }

            double pos = (pct / 100.0) * (values.size() - 1);
            int idx0 = static_cast<int>(std::floor(pos));
            int idx1 = static_cast<int>(std::ceil(pos));

            if (idx0 == idx1)
            {
                return values[idx0];
            }

            double weight = pos - idx0;
            return static_cast<float>(
                values[idx0] * (1.0 - weight) + values[idx1] * weight
                );
        };

    float threshold = percentileFloat(validValues, 65.0);

    cv::Mat binImg = cv::Mat::zeros(band.size(), CV_8UC1);

    for (int y = 0; y < band.rows; ++y)
    {
        for (int x = 0; x < band.cols; ++x)
        {
            if (band.at<float>(y, x) >= threshold)
            {
                binImg.at<uchar>(y, x) = 1;
            }
        }
    }

    int kW = std::max(5, static_cast<int>(11 * scale));

    cv::Mat kernelClose = cv::getStructuringElement(
        cv::MORPH_RECT,
        cv::Size(kW, 1)
    );

    cv::morphologyEx(
        binImg,
        binImg,
        cv::MORPH_CLOSE,
        kernelClose,
        cv::Point(-1, -1),
        1
    );

    std::vector<double> rowCount(binImg.rows, 0.0);
    std::vector<double> rowSum(binImg.rows, 0.0);
    std::vector<double> rowScore(binImg.rows, 0.0);

    for (int y = 0; y < binImg.rows; ++y)
    {
        double count = 0.0;
        double sum = 0.0;

        for (int x = 0; x < binImg.cols; ++x)
        {
            if (binImg.at<uchar>(y, x) > 0)
            {
                count += 1.0;
                sum += static_cast<double>(band.at<float>(y, x));
            }
        }

        rowCount[y] = count;
        rowSum[y] = sum;
        rowScore[y] = count * sum;
    }

    cv::Mat rowScoreMat(
        static_cast<int>(rowScore.size()),
        1,
        CV_64F
    );

    for (int i = 0; i < static_cast<int>(rowScore.size()); ++i)
    {
        rowScoreMat.at<double>(i, 0) = rowScore[i];
    }

    cv::GaussianBlur(rowScoreMat, rowScoreMat, cv::Size(1, 7), 0);

    for (int i = 0; i < static_cast<int>(rowScore.size()); ++i)
    {
        rowScore[i] = rowScoreMat.at<double>(i, 0);
    }

    int tubeWidth = x2 - x1 + 1;
    int minCount = std::max(5, static_cast<int>(0.20 * tubeWidth));

    std::vector<int> validRows;

    for (int y = 0; y < static_cast<int>(rowCount.size()); ++y)
    {
        if (rowCount[y] >= minCount)
        {
            validRows.push_back(y);
        }
    }

    if (validRows.empty())
    {
        return false;
    }

    double maxRowScore = 1e-6;

    for (double v : rowScore)
    {
        maxRowScore = std::max(maxRowScore, v);
    }

    std::vector<UpperInfo> candidates;

    auto meanMat = [](const cv::Mat& mat) -> double
        {
            if (mat.empty())
            {
                return 0.0;
            }

            return cv::mean(mat)[0];
        };

    auto ratioNonZero = [](const cv::Mat& mat) -> double
        {
            if (mat.empty())
            {
                return 0.0;
            }

            double total = static_cast<double>(mat.rows * mat.cols);
            if (total <= 0.0)
            {
                return 0.0;
            }

            return static_cast<double>(cv::countNonZero(mat)) / total;
        };

    auto clampDouble = [](double v, double low, double high) -> double
        {
            return std::max(low, std::min(high, v));
        };

    for (int localR : validRows)
    {
        int fullY = y1 + localR;
        int gap = lowerLineY - fullY;

        if (gap < minGap || gap > maxGap)
        {
            continue;
        }

        int aboveH = std::max(4, static_cast<int>(8 * scale));
        int belowH = std::max(5, static_cast<int>(12 * scale));

        int aboveY1 = std::max(0, fullY - aboveH);
        int aboveY2 = std::max(0, fullY - std::max(1, static_cast<int>(2 * scale)));

        int belowY1 = std::min(h - 1, fullY + std::max(1, static_cast<int>(2 * scale)));
        int belowY2 = std::min(h - 1, fullY + belowH);

        if (aboveY2 <= aboveY1 || belowY2 <= belowY1)
        {
            continue;
        }

        cv::Mat blueAbove = blueScore(
            cv::Range(aboveY1, aboveY2 + 1),
            cv::Range(x1, x2 + 1)
        );

        cv::Mat blueBelow = blueScore(
            cv::Range(belowY1, belowY2 + 1),
            cv::Range(x1, x2 + 1)
        );

        cv::Mat weakAbove = weakBlueMask(
            cv::Range(aboveY1, aboveY2 + 1),
            cv::Range(x1, x2 + 1)
        );

        cv::Mat weakBelow = weakBlueMask(
            cv::Range(belowY1, belowY2 + 1),
            cv::Range(x1, x2 + 1)
        );

        double blueAboveMean = meanMat(blueAbove);
        double blueBelowMean = meanMat(blueBelow);

        double blueDelta = blueBelowMean - blueAboveMean;

        double weakAboveRatio = ratioNonZero(weakAbove);
        double weakBelowRatio = ratioNonZero(weakBelow);
        double weakDelta = weakBelowRatio - weakAboveRatio;

        if (blueDelta < 0.5 && weakBelowRatio < 0.02)
        {
            continue;
        }

        double edgeScore = rowScore[localR] / maxRowScore;

        double coverageScore = std::min(
            1.0,
            rowCount[localR] / std::max(1.0, static_cast<double>(tubeWidth))
        );

        double blueScorePart = clampDouble(blueDelta / 18.0, 0.0, 1.0);
        double weakScorePart = clampDouble(weakDelta / 0.18, 0.0, 1.0);
        double gapScore = clampDouble(
            gap / std::max(1.0, 0.75 * maxGap),
            0.0,
            1.0
        );

        double finalScore =
            edgeScore *
            (0.5 + coverageScore) *
            (1.0 + 1.2 * blueScorePart + 0.8 * weakScorePart) *
            (0.75 + 0.45 * gapScore);

        UpperInfo candidate;
        candidate.valid = true;
        candidate.score = finalScore;
        candidate.fullY = fullY;
        candidate.localR = localR;
        candidate.gap = gap;
        candidate.blueDelta = blueDelta;
        candidate.blueAboveMean = blueAboveMean;
        candidate.blueBelowMean = blueBelowMean;
        candidate.weakAboveRatio = weakAboveRatio;
        candidate.weakBelowRatio = weakBelowRatio;
        candidate.weakDelta = weakDelta;
        candidate.coverage = coverageScore;
        candidate.edgeScore = edgeScore;
        candidate.rowCount = rowCount[localR];

        candidates.push_back(candidate);
    }

    if (candidates.empty())
    {
        return false;
    }

    std::sort(
        candidates.begin(),
        candidates.end(),
        [](const UpperInfo& a, const UpperInfo& b)
        {
            return a.score > b.score;
        }
    );

    upperInfo = candidates.front();
    upperEdgeY = upperInfo.fullY;

    upperPoints.clear();

    int bestLocalY = upperInfo.localR;

    for (int x = 0; x < binImg.cols; ++x)
    {
        if (binImg.at<uchar>(bestLocalY, x) > 0)
        {
            upperPoints.push_back(cv::Point(x1 + x, upperEdgeY));
        }
    }

    return true;
}


bool CapGapDetector::buildRedRectByCurveEndpoints(
    int upperEdgeY,
    const LowerCurve& lowerCurve,
    double scale,
    int imgH,
    int imgW,
    cv::Rect& redBox,
    int& gap,
    int& lowerLineY
)
{
    if (!lowerCurve.valid || lowerCurve.curvePoints.size() < 2)
    {
        return false;
    }

    int marginTop = std::max(1, static_cast<int>(2 * scale));
    int marginBottom = std::max(1, static_cast<int>(2 * scale));

    cv::Point leftPoint = lowerCurve.curvePoints.front();
    cv::Point rightPoint = lowerCurve.curvePoints.back();

    int leftX = std::max(0, std::min(imgW - 1, leftPoint.x));
    int rightX = std::max(0, std::min(imgW - 1, rightPoint.x));

    int leftY = leftPoint.y;
    int rightY = rightPoint.y;

    if (leftX > rightX)
    {
        std::swap(leftX, rightX);
        std::swap(leftY, rightY);
    }

    int topY = upperEdgeY - marginTop;
    int bottomY = std::max(leftY, rightY) + marginBottom;

    topY = std::max(0, std::min(imgH - 1, topY));
    bottomY = std::max(0, std::min(imgH - 1, bottomY));

    if (bottomY <= topY)
    {
        return false;
    }

    redBox = cv::Rect(
        leftX,
        topY,
        rightX - leftX,
        bottomY - topY
    );

    gap = std::max(0, bottomY - upperEdgeY);
    lowerLineY = bottomY;

    return true;
}



bool CapGapDetector::decideDefect(
    int gap,
    int gapThreshold,
    const UpperInfo& upperInfo,
    std::string& reason
)
{
    if (!upperInfo.valid)
    {
        reason = "NO_UPPER_EDGE";
        return false;
    }

    bool okGap = gap > gapThreshold;

    bool okBlueDelta =
        upperInfo.blueDelta >= UPPER_BLUE_DELTA_THRESHOLD;

    bool okCoverage =
        upperInfo.coverage >= UPPER_COVERAGE_THRESHOLD;

    bool okWeak =
        upperInfo.weakBelowRatio >= UPPER_WEAK_BELOW_RATIO_MIN;

    bool defect = okGap && okBlueDelta && okCoverage && okWeak;

    reason =
        "gap_ok=" + std::string(okGap ? "true" : "false") +
        ", blue_delta=" + std::to_string(upperInfo.blueDelta) +
        "/" + std::to_string(UPPER_BLUE_DELTA_THRESHOLD) +
        ", coverage=" + std::to_string(upperInfo.coverage) +
        "/" + std::to_string(UPPER_COVERAGE_THRESHOLD) +
        ", weak_below=" + std::to_string(upperInfo.weakBelowRatio) +
        "/" + std::to_string(UPPER_WEAK_BELOW_RATIO_MIN);

    return defect;
}


DetectionResult CapGapDetector::detect(const ImageContext& ctx, bool debug)
{
    DetectionResult result;
    result.typeId = "01";
    result.typeName = "¸ÇÃ±·ìÏ¶";
    result.resultImage = ctx.image.clone();

    if (ctx.image.empty())
    {
        result.ok = false;
        result.defect = false;
        result.score = 0.0;
        result.message = "01¼ì²âÊ§°Ü£ºÍ¼ÏñÎª¿Õ";
        return result;
    }

    int h = ctx.image.rows;
    int w = ctx.image.cols;

    double scale = static_cast<double>(h) / 2048.0;
    int gapThreshold = std::max(
        8,
        static_cast<int>(GAP_THRESHOLD_BASE * scale)
    );

    cv::Mat hsv;
    cv::cvtColor(ctx.image, hsv, cv::COLOR_BGR2HSV);

    cv::Mat strongBlueMask;
    cv::inRange(
        hsv,
        cv::Scalar(90, 80, 30),
        cv::Scalar(145, 255, 255),
        strongBlueMask
    );
    strongBlueMask = cleanMask(strongBlueMask, 5);

    cv::Mat strictBlueMask;
    cv::inRange(
        hsv,
        cv::Scalar(90, 135, 30),
        cv::Scalar(145, 255, 255),
        strictBlueMask
    );
    strictBlueMask = cleanMask(strictBlueMask, 5);

    cv::Mat weakBlueMaskFull;
    cv::inRange(
        hsv,
        cv::Scalar(95, 45, 40),
        cv::Scalar(140, 255, 245),
        weakBlueMaskFull
    );
    weakBlueMaskFull = cleanMask(weakBlueMaskFull, 3);

    std::vector<int> rowProj(h, 0);

    for (int y = 0; y < h; ++y)
    {
        rowProj[y] = cv::countNonZero(strictBlueMask.row(y));
    }

    cv::Mat rowProjMat(h, 1, CV_32F);

    for (int y = 0; y < h; ++y)
    {
        rowProjMat.at<float>(y, 0) = static_cast<float>(rowProj[y]);
    }

    cv::blur(rowProjMat, rowProjMat, cv::Size(1, 21));

    std::vector<int> rowProjSmooth(h, 0);
    double maxProj = 0.0;

    for (int y = 0; y < h; ++y)
    {
        double v = rowProjMat.at<float>(y, 0);
        rowProjSmooth[y] = static_cast<int>(v);
        maxProj = std::max(maxProj, v);
    }

    int rowThr = static_cast<int>(
        std::max(0.025 * w, 0.30 * maxProj)
        );

    int yLowerRough = findFirstStableRow(
        rowProjSmooth,
        static_cast<int>(0.20 * h),
        rowThr,
        std::max(8, static_cast<int>(15 * scale))
    );

    if (yLowerRough < 0)
    {
        result.ok = false;
        result.defect = false;
        result.score = 0.0;
        result.message = "01¼ì²âÊ§°Ü£ºÃ»ÓÐÕÒµ½Ç¿À¶É«¸ÇÃ±¶¥²¿";
        return result;
    }

    int yBand1 = std::max(
        0,
        yLowerRough - static_cast<int>(20 * scale)
    );

    int yBand2 = std::min(
        h - 1,
        yLowerRough + static_cast<int>(220 * scale)
    );

    std::vector<int> colCount(w, 0);

    for (int x = 0; x < w; ++x)
    {
        cv::Mat colRoi = strongBlueMask(
            cv::Range(yBand1, yBand2 + 1),
            cv::Range(x, x + 1)
        );

        colCount[x] = cv::countNonZero(colRoi);
    }

    int colThr = static_cast<int>(
        std::max(6.0, 0.06 * (yBand2 - yBand1 + 1))
        );

    std::vector<int> cols;

    for (int x = 0; x < w; ++x)
    {
        if (colCount[x] > colThr)
        {
            cols.push_back(x);
        }
    }

    int runStart = 0;
    int runEnd = 0;

    if (!longestRun(cols, runStart, runEnd))
    {
        result.ok = false;
        result.defect = false;
        result.score = 0.0;
        result.message = "01¼ì²âÊ§°Ü£ºÃ»ÓÐÕÒµ½À¶É«¸ÇÃ±ºáÏò·¶Î§";
        return result;
    }

    int searchPadX = std::max(3, static_cast<int>(6 * scale));

    int xSearch1 = std::max(0, runStart - searchPadX);
    int xSearch2 = std::min(w - 1, runEnd + searchPadX);

    int lowerY = 0;
    std::vector<cv::Point> lowerPoints;

    bool lowerOk = estimateLowerBoundary(
        strictBlueMask,
        strongBlueMask,
        xSearch1,
        xSearch2,
        yLowerRough - std::max(8, static_cast<int>(15 * scale)),
        yLowerRough + std::max(25, static_cast<int>(55 * scale)),
        lowerY,
        lowerPoints
    );

    if (!lowerOk)
    {
        lowerY = yLowerRough;
        lowerPoints.clear();
    }

    int tubeX1 = 0;
    int tubeX2 = 0;

    bool tubeOk = getTightTubeXRange(
        strongBlueMask,
        lowerY + std::max(2, static_cast<int>(3 * scale)),
        lowerY + std::max(12, static_cast<int>(28 * scale)),
        tubeX1,
        tubeX2
    );

    if (!tubeOk)
    {
        tubeX1 = runStart;
        tubeX2 = runEnd;
    }

    int shrinkX = std::max(1, static_cast<int>(2 * scale));

    tubeX1 = std::max(0, tubeX1 + shrinkX);
    tubeX2 = std::min(w - 1, tubeX2 - shrinkX);

    LowerCurve lowerCurve = fitCurveFromLowerPoints(
        lowerPoints,
        tubeX1,
        tubeX2
    );

    int curveLeftX = tubeX1;
    int curveRightX = tubeX2;

    if (lowerCurve.valid)
    {
        curveLeftX = lowerCurve.curvePoints.front().x;
        curveRightX = lowerCurve.curvePoints.back().x;
    }

    int edgeRoiUp = std::max(
        25,
        static_cast<int>(EDGE_ROI_UP_BASE * scale)
    );

    int edgeRoiDown = std::max(
        20,
        static_cast<int>(EDGE_ROI_DOWN_BASE * scale)
    );

    int edgeY1 = std::max(0, lowerY - edgeRoiUp);
    int edgeY2 = std::min(h - 1, lowerY + edgeRoiDown);

    int edgeX1 = std::max(0, curveLeftX);
    int edgeX2 = std::min(w - 1, curveRightX);

    std::vector<cv::Mat> bgrChannels;
    cv::split(ctx.image, bgrChannels);

    cv::Mat bFloat;
    cv::Mat gFloat;
    cv::Mat rFloat;

    bgrChannels[0].convertTo(bFloat, CV_32F);
    bgrChannels[1].convertTo(gFloat, CV_32F);
    bgrChannels[2].convertTo(rFloat, CV_32F);

    cv::Mat blueScoreFloat = bFloat - 0.45 * gFloat - 0.55 * rFloat;

    cv::Mat blueScoreClipped;
    cv::threshold(blueScoreFloat, blueScoreClipped, 0, 0, cv::THRESH_TOZERO);
    cv::threshold(blueScoreClipped, blueScoreClipped, 255, 255, cv::THRESH_TRUNC);

    cv::Mat blueScore;
    blueScoreClipped.convertTo(blueScore, CV_8U);

    cv::Mat blueScoreBlur;
    cv::GaussianBlur(blueScore, blueScoreBlur, cv::Size(5, 5), 1.0);

    cv::Mat gray;
    cv::cvtColor(ctx.image, gray, cv::COLOR_BGR2GRAY);

    cv::Mat grayBlur;
    cv::GaussianBlur(gray, grayBlur, cv::Size(5, 5), 1.0);

    cv::Mat sobelBlueY;
    cv::Mat sobelGrayY;

    cv::Sobel(blueScoreBlur, sobelBlueY, CV_32F, 0, 1, 3);
    cv::Sobel(grayBlur, sobelGrayY, CV_32F, 0, 1, 3);

    cv::Mat edgeGrayAbs;
    cv::Mat edgeBlueAbs;

    cv::absdiff(sobelGrayY, cv::Scalar(0), edgeGrayAbs);
    cv::absdiff(sobelBlueY, cv::Scalar(0), edgeBlueAbs);

    cv::Mat edgeUpperFull =
        0.60 * edgeGrayAbs + 0.40 * edgeBlueAbs;

    cv::Mat edgeUpper = cv::Mat::zeros(
        edgeUpperFull.size(),
        CV_32F
    );

    cv::Mat weakBlueMask = cv::Mat::zeros(
        weakBlueMaskFull.size(),
        CV_8UC1
    );

    edgeUpperFull(
        cv::Range(edgeY1, edgeY2 + 1),
        cv::Range(edgeX1, edgeX2 + 1)
    ).copyTo(
        edgeUpper(
            cv::Range(edgeY1, edgeY2 + 1),
            cv::Range(edgeX1, edgeX2 + 1)
        )
    );

    weakBlueMaskFull(
        cv::Range(edgeY1, edgeY2 + 1),
        cv::Range(edgeX1, edgeX2 + 1)
    ).copyTo(
        weakBlueMask(
            cv::Range(edgeY1, edgeY2 + 1),
            cv::Range(edgeX1, edgeX2 + 1)
        )
    );

    cv::Rect edgeFocusBox(
        edgeX1,
        edgeY1,
        edgeX2 - edgeX1,
        edgeY2 - edgeY1
    );

    cv::Rect redBox;
    bool hasRedBox = false;
    int gap = 0;
    int lowerLineY = 0;
    int upperEdgeY = 0;
    std::vector<cv::Point> upperPoints;
    UpperInfo upperInfo;
    std::string decisionReason;

    if (lowerCurve.valid)
    {
        int leftY = lowerCurve.curvePoints.front().y;
        int rightY = lowerCurve.curvePoints.back().y;

        lowerLineY = std::max(leftY, rightY);

        bool upperOk = estimateUpperEdgeY(
            edgeUpper,
            blueScore,
            weakBlueMask,
            curveLeftX,
            curveRightX,
            lowerLineY,
            scale,
            upperEdgeY,
            upperPoints,
            upperInfo
        );

        if (upperOk)
        {
            hasRedBox = buildRedRectByCurveEndpoints(
                upperEdgeY,
                lowerCurve,
                scale,
                h,
                w,
                redBox,
                gap,
                lowerLineY
            );
        }
    }

    bool defect = decideDefect(
        gap,
        gapThreshold,
        upperInfo,
        decisionReason
    );

    cv::Mat output = ctx.image.clone();

    if (hasRedBox && (defect || DRAW_BOX_WHEN_OK))
    {
        cv::rectangle(
            output,
            redBox,
            cv::Scalar(0, 0, 255),
            std::max(2, static_cast<int>(2 * scale)),
            cv::LINE_AA
        );
    }

    if (lowerCurve.valid)
    {
        drawCurve(
            output,
            lowerCurve,
            cv::Scalar(255, 0, 0),
            std::max(3, static_cast<int>(3 * scale))
        );
    }

    std::string label = defect ? "DEFECT" : "OK";
    cv::Scalar labelColor = defect ?
        cv::Scalar(0, 0, 255) :
        cv::Scalar(0, 255, 0);

    double upperBlueDelta = upperInfo.valid ? upperInfo.blueDelta : 0.0;

    std::string text =
        label +
        " gap=" + std::to_string(gap) +
        "px threshold=" + std::to_string(gapThreshold) +
        "px delta=" + std::to_string(upperBlueDelta);

    cv::putText(
        output,
        text,
        cv::Point(
            std::max(20, static_cast<int>(20 * scale)),
            std::max(60, static_cast<int>(60 * scale))
        ),
        cv::FONT_HERSHEY_SIMPLEX,
        std::max(0.7, 1.5 * scale),
        labelColor,
        std::max(2, static_cast<int>(3 * scale)),
        cv::LINE_AA
    );

    result.resultImage = output;
    result.defect = defect;
    result.ok = true;

    double blueDelta = upperInfo.valid ? upperInfo.blueDelta : 0.0;
    double coverage = upperInfo.valid ? upperInfo.coverage : 0.0;
    double weakRatio = upperInfo.valid ? upperInfo.weakBelowRatio : 0.0;

    double score = 0.10;

    if (lowerCurve.valid)
    {
        score += 0.25;
    }

    if (hasRedBox)
    {
        score += 0.15;
    }

    score += std::min(
        0.20,
        std::max(0.0, static_cast<double>(gap) / std::max(1, gapThreshold) - 0.6) * 0.18
    );

    score += std::min(
        0.15,
        std::max(0.0, blueDelta) / 80.0
    );

    score += std::min(
        0.10,
        coverage * 0.10
    );

    score += std::min(
        0.10,
        weakRatio * 0.25
    );

    if (defect)
    {
        score += 0.20;
    }

    result.score = std::min(0.98, score);

    if (hasRedBox)
    {
        result.boxes.push_back(redBox);
        result.centers.push_back(cv::Point(
            redBox.x + redBox.width / 2,
            redBox.y + redBox.height / 2
        ));
    }

    result.metrics["gap"] = static_cast<double>(gap);
    result.metrics["threshold"] = static_cast<double>(gapThreshold);
    result.metrics["lower_y"] = static_cast<double>(lowerY);
    result.metrics["lower_line_y"] = static_cast<double>(lowerLineY);
    result.metrics["upper_edge_y"] = static_cast<double>(upperEdgeY);
    result.metrics["blue_delta"] = blueDelta;
    result.metrics["coverage"] = coverage;
    result.metrics["weak_below_ratio"] = weakRatio;
    result.metrics["has_lower_edge_curve"] = lowerCurve.valid ? 1.0 : 0.0;
    result.metrics["has_red_box"] = hasRedBox ? 1.0 : 0.0;

    result.message = defect ?
        "¼ì²âµ½¸ÇÃ±·ìÏ¶" :
        "Î´¼ì²âµ½Ã÷ÏÔ¸ÇÃ±·ìÏ¶";

    return result;
}