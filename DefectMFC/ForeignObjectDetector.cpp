#include "pch.h"
#include "ForeignObjectDetector.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace
{
    const double LEFT_CUT_RATIO = 0.18;
    const double RIGHT_CUT_RATIO = 0.94;

    const double ROI_TOP_SHRINK_RATIO = 0.08;
    const double ROI_BOTTOM_SHRINK_RATIO = 0.08;

    const double VALID_TOP_RATIO = 0.02;
    const double VALID_BOTTOM_RATIO = 0.02;
    const double VALID_LEFT_RATIO = 0.18;
    const double VALID_RIGHT_RATIO = 0.93;

    const double PERCENTILE_COLOR = 99.2;

    const double MIN_AREA = 20.0;
    const double MIN_LONG = 25.0;
    const double MIN_ASPECT = 2.0;

    const int PREFERRED_ANGLES[] = { 30, 35, 40, 140, 145, 150 };
}

cv::Mat ForeignObjectDetector::normalizeU8(const cv::Mat& src)
{
    cv::Mat srcFloat;
    src.convertTo(srcFloat, CV_32F);

    cv::Mat normalized;
    cv::normalize(srcFloat, normalized, 0, 255, cv::NORM_MINMAX);

    cv::Mat dst;
    normalized.convertTo(dst, CV_8U);

    return dst;
}

double ForeignObjectDetector::rectTheta(const cv::RotatedRect& rect)
{
    double rw = rect.size.width;
    double rh = rect.size.height;
    double angle = rect.angle;

    double theta = (rw < rh) ? angle + 90.0 : angle;

    theta = std::fmod(theta, 180.0);

    if (theta < 0)
    {
        theta += 180.0;
    }

    return theta;
}

bool ForeignObjectDetector::angleOk(double theta)
{
    return (18.0 <= theta && theta <= 75.0) ||
        (105.0 <= theta && theta <= 162.0);
}

cv::Mat ForeignObjectDetector::makeLineKernel(
    int size,
    double angleDeg,
    int width,
    bool zeroMean
)
{
    if (size % 2 == 0)
    {
        size += 1;
    }

    cv::Mat kernel = cv::Mat::zeros(size, size, CV_32F);

    int c = size / 2;
    int length = size - 4;

    double angle = angleDeg * CV_PI / 180.0;

    double dx = std::cos(angle) * length / 2.0;
    double dy = std::sin(angle) * length / 2.0;

    cv::Point p1(
        static_cast<int>(std::round(c - dx)),
        static_cast<int>(std::round(c - dy))
    );

    cv::Point p2(
        static_cast<int>(std::round(c + dx)),
        static_cast<int>(std::round(c + dy))
    );

    cv::line(
        kernel,
        p1,
        p2,
        cv::Scalar(1.0),
        width,
        cv::LINE_AA
    );

    double sumValue = cv::sum(kernel)[0];

    if (sumValue > 0.0)
    {
        kernel /= sumValue;
    }

    if (zeroMean)
    {
        cv::Scalar meanValue = cv::mean(kernel);
        kernel -= meanValue[0];

        cv::Mat kernelSq;
        cv::multiply(kernel, kernel, kernelSq);

        double normValue = std::sqrt(cv::sum(kernelSq)[0]);

        if (normValue > 0.0)
        {
            kernel /= normValue;
        }
    }

    return kernel;
}

cv::Mat ForeignObjectDetector::lineResponse(
    const cv::Mat& srcU8,
    const std::vector<int>& angles,
    const std::vector<int>& sizes
)
{
    cv::Mat srcFloat;
    srcU8.convertTo(srcFloat, CV_32F);

    cv::Mat response = cv::Mat::zeros(srcU8.size(), CV_32F);

    for (int size : sizes)
    {
        for (int angle : angles)
        {
            cv::Mat kernel = makeLineKernel(size, angle, 1, true);

            cv::Mat r;
            cv::filter2D(
                srcFloat,
                r,
                CV_32F,
                kernel
            );

            cv::Mat absR;
            cv::absdiff(r, cv::Scalar(0), absR);

            cv::max(response, absR, response);
        }
    }

    return normalizeU8(response);
}


void ForeignObjectDetector::locateTubeRoi(
    const cv::Mat& image,
    cv::Rect& roiRect,
    cv::Mat& blueMask,
    cv::Mat& roiVis
)
{
    int h = image.rows;
    int w = image.cols;

    std::vector<cv::Mat> bgr;
    cv::split(image, bgr);

    cv::Mat b16;
    cv::Mat g16;
    cv::Mat r16;

    bgr[0].convertTo(b16, CV_16S);
    bgr[1].convertTo(g16, CV_16S);
    bgr[2].convertTo(r16, CV_16S);

    cv::Mat cond1 = (b16 - r16) > 8;
    cv::Mat cond2 = (b16 - g16) > -4;
    cv::Mat cond3 = bgr[0] > 45;

    cv::Mat temp;
    cv::bitwise_and(cond1, cond2, temp);
    cv::bitwise_and(temp, cond3, blueMask);

    blueMask.convertTo(blueMask, CV_8U);

    cv::morphologyEx(
        blueMask,
        blueMask,
        cv::MORPH_OPEN,
        cv::Mat::ones(3, 9, CV_8U)
    );

    int xa = static_cast<int>(w * 0.08);
    int xb = static_cast<int>(w * 0.92);

    std::vector<float> proj(h, 0.0f);

    for (int y = 0; y < h; ++y)
    {
        cv::Mat rowRoi = blueMask(
            cv::Range(y, y + 1),
            cv::Range(xa, xb)
        );

        proj[y] = static_cast<float>(cv::countNonZero(rowRoi)) /
            static_cast<float>(std::max(1, xb - xa));
    }

    cv::Mat projMat(h, 1, CV_32F);

    for (int y = 0; y < h; ++y)
    {
        projMat.at<float>(y, 0) = proj[y];
    }

    cv::GaussianBlur(projMat, projMat, cv::Size(1, 41), 0);

    double maxProj = 0.0;

    for (int y = 0; y < h; ++y)
    {
        maxProj = std::max(maxProj, static_cast<double>(projMat.at<float>(y, 0)));
    }

    double thr = std::max(0.08, maxProj * 0.35);

    std::vector<int> ys;

    for (int y = 0; y < h; ++y)
    {
        if (projMat.at<float>(y, 0) > thr)
        {
            ys.push_back(y);
        }
    }

    bool ok = false;
    int top = 0;
    int bottom = 0;

    if (!ys.empty())
    {
        int bestStart = ys[0];
        int bestEnd = ys[0];

        int currentStart = ys[0];
        int currentEnd = ys[0];

        for (size_t i = 1; i < ys.size(); ++i)
        {
            int yy = ys[i];

            if (yy == currentEnd + 1)
            {
                currentEnd = yy;
            }
            else
            {
                if (currentEnd - currentStart > bestEnd - bestStart)
                {
                    bestStart = currentStart;
                    bestEnd = currentEnd;
                }

                currentStart = yy;
                currentEnd = yy;
            }
        }

        if (currentEnd - currentStart > bestEnd - bestStart)
        {
            bestStart = currentStart;
            bestEnd = currentEnd;
        }

        top = bestStart;
        bottom = bestEnd;

        if (0.06 * h < (bottom - top) && (bottom - top) < 0.28 * h)
        {
            ok = true;
        }
    }

    if (!ok)
    {
        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

        cv::Mat blur;
        cv::GaussianBlur(gray, blur, cv::Size(5, 5), 0);

        cv::Mat gy;
        cv::Sobel(blur, gy, CV_32F, 0, 1, 3);

        cv::Mat gyAbs;
        cv::absdiff(gy, cv::Scalar(0), gyAbs);

        int xEdge1 = static_cast<int>(w * 0.18);
        int xEdge2 = static_cast<int>(w * 0.85);

        std::vector<float> proj2(h, 0.0f);

        for (int y = 0; y < h; ++y)
        {
            cv::Mat rowRoi = gyAbs(
                cv::Range(y, y + 1),
                cv::Range(xEdge1, xEdge2)
            );

            proj2[y] = static_cast<float>(cv::mean(rowRoi)[0]);
        }

        cv::Mat proj2Mat(h, 1, CV_32F);

        for (int y = 0; y < h; ++y)
        {
            proj2Mat.at<float>(y, 0) = proj2[y];
        }

        cv::GaussianBlur(proj2Mat, proj2Mat, cv::Size(1, 31), 0);

        std::vector<int> sortedY(h);

        for (int y = 0; y < h; ++y)
        {
            sortedY[y] = y;
        }

        std::sort(
            sortedY.begin(),
            sortedY.end(),
            [&](int a, int b)
            {
                return proj2Mat.at<float>(a, 0) > proj2Mat.at<float>(b, 0);
            }
        );

        bool hasBest = false;
        double bestScore = 0.0;
        int bestTop = 0;
        int bestBottom = 0;

        int limit = std::min(80, h);

        for (int i = 0; i < limit; ++i)
        {
            for (int j = 0; j < limit; ++j)
            {
                int ya = sortedY[i];
                int yb = sortedY[j];

                if (ya == yb)
                {
                    continue;
                }

                int a = std::min(ya, yb);
                int b = std::max(ya, yb);
                int d = b - a;

                if (0.06 * h < d && d < 0.22 * h && 0.20 * h < a && a < 0.70 * h)
                {
                    double score =
                        proj2Mat.at<float>(a, 0) +
                        proj2Mat.at<float>(b, 0);

                    if (!hasBest || score > bestScore)
                    {
                        hasBest = true;
                        bestScore = score;
                        bestTop = a;
                        bestBottom = b;
                    }
                }
            }
        }

        if (hasBest)
        {
            top = bestTop;
            bottom = bestBottom;
        }
        else
        {
            top = static_cast<int>(h * 0.35);
            bottom = static_cast<int>(h * 0.52);
        }
    }

    int margin = static_cast<int>(std::max(8.0, 0.015 * h));

    int y1 = std::max(0, top - margin);
    int y2 = std::min(h, bottom + margin);

    int roiH = y2 - y1;

    int topShrink = static_cast<int>(roiH * ROI_TOP_SHRINK_RATIO);
    int bottomShrink = static_cast<int>(roiH * ROI_BOTTOM_SHRINK_RATIO);

    y1 = std::min(y2 - 5, y1 + topShrink);
    y2 = std::max(y1 + 5, y2 - bottomShrink);

    int x1 = static_cast<int>(w * LEFT_CUT_RATIO);
    int x2 = static_cast<int>(w * RIGHT_CUT_RATIO);

    roiRect = cv::Rect(
        x1,
        y1,
        x2 - x1,
        y2 - y1
    );

    roiVis = image.clone();

    cv::rectangle(
        roiVis,
        roiRect,
        cv::Scalar(0, 255, 0),
        3
    );

    cv::putText(
        roiVis,
        "tube ROI",
        cv::Point(x1, std::max(30, y1 - 10)),
        cv::FONT_HERSHEY_SIMPLEX,
        0.9,
        cv::Scalar(0, 255, 0),
        2
    );
}  

void ForeignObjectDetector::buildColorFeature(
    const cv::Mat& roi,
    cv::Mat& colorWork
)
{
    cv::Mat lab;
    cv::cvtColor(roi, lab, cv::COLOR_BGR2Lab);

    std::vector<cv::Mat> labChannels;
    cv::split(lab, labChannels);

    cv::Mat aFloat;
    cv::Mat bLabFloat;

    labChannels[1].convertTo(aFloat, CV_32F);
    labChannels[2].convertTo(bLabFloat, CV_32F);

    std::vector<cv::Mat> bgrChannels;
    cv::split(roi, bgrChannels);

    cv::Mat bFloat;
    cv::Mat gFloat;
    cv::Mat rFloat;

    bgrChannels[0].convertTo(bFloat, CV_32F);
    bgrChannels[1].convertTo(gFloat, CV_32F);
    bgrChannels[2].convertTo(rFloat, CV_32F);

    cv::Mat color1 =
        rFloat -
        0.85 * bFloat -
        0.15 * gFloat;

    cv::threshold(
        color1,
        color1,
        0,
        0,
        cv::THRESH_TOZERO
    );

    cv::Mat color2 =
        (aFloat - 128.0) * 1.0 +
        (bLabFloat - 128.0) * 0.7;

    cv::threshold(
        color2,
        color2,
        0,
        0,
        cv::THRESH_TOZERO
    );

    cv::Mat colorExcess;
    cv::max(color1, color2, colorExcess);

    colorExcess = normalizeU8(colorExcess);

    cv::Mat colorBg;
    cv::GaussianBlur(
        colorExcess,
        colorBg,
        cv::Size(0, 0),
        25,
        7
    );

    cv::Mat colorSub;
    cv::subtract(colorExcess, colorBg, colorSub);

    colorWork = normalizeU8(colorSub);

    cv::GaussianBlur(
        colorWork,
        colorWork,
        cv::Size(3, 3),
        0
    );
}

std::vector<ForeignCandidate> ForeignObjectDetector::extractCandidates(
    const cv::Mat& roi,
    const cv::Mat& colorWork
)
{
    int rh = roi.rows;
    int rw = roi.cols;

    std::vector<int> angles;

    for (int a = 18; a <= 75; a += 4)
    {
        angles.push_back(a);
    }

    for (int a = 105; a <= 162; a += 4)
    {
        angles.push_back(a);
    }

    std::vector<int> sizes;

    double ratios[] = { 0.12, 0.18, 0.25, 0.34 };

    for (double ratio : ratios)
    {
        int size = static_cast<int>(std::round(rh * ratio));
        size = std::max(25, std::min(101, size));

        if (size % 2 == 0)
        {
            size += 1;
        }

        sizes.push_back(size);
    }

    std::sort(sizes.begin(), sizes.end());
    sizes.erase(
        std::unique(sizes.begin(), sizes.end()),
        sizes.end()
    );

    cv::Mat respColor = lineResponse(colorWork, angles, sizes);

    cv::Mat validMask = cv::Mat::zeros(rh, rw, CV_8UC1);

    int mt = std::max(5, static_cast<int>(VALID_TOP_RATIO * rh));
    int mb = std::max(5, static_cast<int>(VALID_BOTTOM_RATIO * rh));
    int ml = static_cast<int>(VALID_LEFT_RATIO * rw);
    int mr = static_cast<int>(VALID_RIGHT_RATIO * rw);

    cv::Rect validRect(
        ml,
        mt,
        std::max(1, mr - ml),
        std::max(1, rh - mb - mt)
    );

    validMask(validRect).setTo(255);

    std::vector<uchar> validValues;

    for (int y = 0; y < rh; ++y)
    {
        for (int x = 0; x < rw; ++x)
        {
            if (validMask.at<uchar>(y, x) > 0)
            {
                validValues.push_back(respColor.at<uchar>(y, x));
            }
        }
    }

    std::sort(validValues.begin(), validValues.end());

    auto percentileUchar = [](const std::vector<uchar>& values, double pct) -> double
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
                return static_cast<double>(values[idx0]);
            }

            double weight = pos - idx0;
            return values[idx0] * (1.0 - weight) + values[idx1] * weight;
        };

    double thrColor = percentileUchar(validValues, PERCENTILE_COLOR);
    thrColor = std::max(18.0, thrColor);

    cv::Mat binary = cv::Mat::zeros(rh, rw, CV_8UC1);

    for (int y = 0; y < rh; ++y)
    {
        for (int x = 0; x < rw; ++x)
        {
            if (respColor.at<uchar>(y, x) >= thrColor &&
                validMask.at<uchar>(y, x) > 0)
            {
                binary.at<uchar>(y, x) = 255;
            }
        }
    }

    cv::Mat kernelClose = cv::getStructuringElement(
        cv::MORPH_ELLIPSE,
        cv::Size(5, 3)
    );

    cv::morphologyEx(
        binary,
        binary,
        cv::MORPH_CLOSE,
        kernelClose
    );

    cv::Mat kernelOpen = cv::Mat::ones(2, 2, CV_8U);

    cv::morphologyEx(
        binary,
        binary,
        cv::MORPH_OPEN,
        kernelOpen
    );

    std::vector<std::vector<cv::Point>> contours;

    cv::findContours(
        binary,
        contours,
        cv::RETR_EXTERNAL,
        cv::CHAIN_APPROX_SIMPLE
    );

    std::vector<ForeignCandidate> candidates;

    for (const auto& contour : contours)
    {
        double area = cv::contourArea(contour);

        if (area < MIN_AREA)
        {
            continue;
        }

        cv::RotatedRect rect = cv::minAreaRect(contour);

        double rwRect = rect.size.width;
        double rhRect = rect.size.height;

        double longSide = std::max(rwRect, rhRect);
        double shortSide = std::max(1.0, std::min(rwRect, rhRect));

        double aspect = longSide / shortSide;
        double theta = rectTheta(rect);

        cv::Rect bbox = cv::boundingRect(contour);

        double cy = bbox.y + bbox.height / 2.0;

        if (!angleOk(theta))
        {
            continue;
        }

        if (longSide < MIN_LONG)
        {
            continue;
        }

        if (aspect < MIN_ASPECT)
        {
            continue;
        }

        if (bbox.width > 0.45 * rw || bbox.height > 0.80 * rh)
        {
            continue;
        }

        cv::Mat cntMask = cv::Mat::zeros(binary.size(), CV_8UC1);

        std::vector<std::vector<cv::Point>> oneContour;
        oneContour.push_back(contour);

        cv::drawContours(
            cntMask,
            oneContour,
            -1,
            cv::Scalar(255),
            -1
        );

        double meanResp = cv::mean(respColor, cntMask)[0];

        double preferDiag = 1e9;

        for (int a : PREFERRED_ANGLES)
        {
            preferDiag = std::min(preferDiag, std::abs(theta - a));
        }

        double topPenalty = std::max(0.0, rh * 0.35 - cy) * 0.8;

        double shallowAnglePenalty = 0.0;

        if (theta < 25.0)
        {
            shallowAnglePenalty = (25.0 - theta) * 8.0;
        }
        else if (theta > 155.0)
        {
            shallowAnglePenalty = (theta - 155.0) * 8.0;
        }

        double score =
            longSide * 2.0 +
            aspect * 35.0 +
            area * 0.08 +
            meanResp * 0.3 -
            preferDiag * 2.0 -
            topPenalty -
            shallowAnglePenalty;

        ForeignCandidate candidate;
        candidate.contour = contour;
        candidate.theta = theta;
        candidate.aspect = aspect;
        candidate.score = score;

        candidates.push_back(candidate);
    }

    std::sort(
        candidates.begin(),
        candidates.end(),
        [](const ForeignCandidate& a, const ForeignCandidate& b)
        {
            return a.score > b.score;
        }
    );

    return candidates;
}


std::map<std::string, double> ForeignObjectDetector::analyzeBBoxColor(
    const cv::Mat& image,
    const cv::Rect& box
)
{
    std::map<std::string, double> metrics;

    metrics["sat_mean"] = 0.0;
    metrics["val_mean"] = 0.0;
    metrics["brown_ratio"] = 0.0;
    metrics["dark_ratio"] = 0.0;
    metrics["rb_mean"] = 0.0;
    metrics["blue_gray_like"] = 1.0;

    if (image.empty() || box.width <= 0 || box.height <= 0)
    {
        return metrics;
    }

    int x1 = std::max(0, std::min(image.cols - 1, box.x));
    int y1 = std::max(0, std::min(image.rows - 1, box.y));
    int x2 = std::max(0, std::min(image.cols - 1, box.x + box.width));
    int y2 = std::max(0, std::min(image.rows - 1, box.y + box.height));

    if (x2 < x1)
    {
        std::swap(x1, x2);
    }

    if (y2 < y1)
    {
        std::swap(y1, y2);
    }

    if (x2 <= x1 || y2 <= y1)
    {
        return metrics;
    }

    cv::Rect safeBox(
        x1,
        y1,
        x2 - x1,
        y2 - y1
    );

    cv::Mat roi = image(safeBox).clone();

    cv::Mat hsv;
    cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);

    std::vector<cv::Mat> hsvChannels;
    cv::split(hsv, hsvChannels);

    cv::Mat hChannel = hsvChannels[0];
    cv::Mat sChannel = hsvChannels[1];
    cv::Mat vChannel = hsvChannels[2];

    metrics["sat_mean"] = cv::mean(sChannel)[0];
    metrics["val_mean"] = cv::mean(vChannel)[0];

    cv::Mat brownMask;
    cv::inRange(
        hsv,
        cv::Scalar(5, 45, 30),
        cv::Scalar(40, 255, 235),
        brownMask
    );

    cv::Mat darkMask = vChannel < 155;

    double totalPixels = static_cast<double>(roi.rows * roi.cols);

    if (totalPixels > 0.0)
    {
        metrics["brown_ratio"] =
            static_cast<double>(cv::countNonZero(brownMask)) / totalPixels;

        metrics["dark_ratio"] =
            static_cast<double>(cv::countNonZero(darkMask)) / totalPixels;
    }

    std::vector<cv::Mat> bgrChannels;
    cv::split(roi, bgrChannels);

    cv::Mat bFloat;
    cv::Mat rFloat;

    bgrChannels[0].convertTo(bFloat, CV_32F);
    bgrChannels[2].convertTo(rFloat, CV_32F);

    cv::Mat rbDiff = rFloat - bFloat;

    metrics["rb_mean"] = cv::mean(rbDiff)[0];

    double satMean = metrics["sat_mean"];
    double rbMean = metrics["rb_mean"];

    metrics["blue_gray_like"] =
        (satMean < 45.0 && rbMean < 8.0) ? 1.0 : 0.0;

    return metrics;
}


DetectionResult ForeignObjectDetector::drawResult(
    const cv::Mat& image,
    const cv::Point& roiOffset,
    const ForeignCandidate& candidate
)
{
    DetectionResult result;
    result.typeId = "03";
    result.typeName = "试管内异物";
    result.defect = true;
    result.ok = true;
    result.resultImage = image.clone();

    std::vector<cv::Point> globalContour;

    for (const auto& p : candidate.contour)
    {
        globalContour.push_back(cv::Point(
            p.x + roiOffset.x,
            p.y + roiOffset.y
        ));
    }

    cv::Rect bbox = cv::boundingRect(globalContour);

    int margin = 8;

    int bx = std::max(0, bbox.x - margin);
    int by = std::max(0, bbox.y - margin);

    int bw = std::min(image.cols - bx, bbox.width + 2 * margin);
    int bh = std::min(image.rows - by, bbox.height + 2 * margin);

    cv::Rect finalBox(bx, by, bw, bh);

    int centerX = bx + bw / 2;
    int centerY = by + bh / 2;

    cv::rectangle(
        result.resultImage,
        finalBox,
        cv::Scalar(0, 0, 255),
        2
    );

    std::string label =
        "worm X:" + std::to_string(centerX) +
        ", Y:" + std::to_string(centerY);

    cv::putText(
        result.resultImage,
        label,
        cv::Point(bx, std::max(30, by - 10)),
        cv::FONT_HERSHEY_SIMPLEX,
        0.75,
        cv::Scalar(0, 0, 255),
        2
    );

    result.boxes.push_back(finalBox);
    result.centers.push_back(cv::Point(centerX, centerY));

    result.metrics["theta"] = candidate.theta;
    result.metrics["aspect"] = candidate.aspect;
    result.metrics["raw_score"] = candidate.score;

    return result;
}

DetectionResult ForeignObjectDetector::detect(const ImageContext& ctx, bool debug)
{
    DetectionResult result;
    result.typeId = "03";
    result.typeName = "试管内异物";
    result.resultImage = ctx.image.clone();

    if (ctx.image.empty())
    {
        result.ok = false;
        result.defect = false;
        result.score = 0.0;
        result.message = "03检测失败：图像为空";
        return result;
    }

    cv::Rect roiRect;
    cv::Mat blueMask;
    cv::Mat roiVis;

    locateTubeRoi(
        ctx.image,
        roiRect,
        blueMask,
        roiVis
    );

    cv::Mat roi = ctx.image(roiRect).clone();

    cv::Mat colorWork;
    buildColorFeature(roi, colorWork);

    std::vector<ForeignCandidate> candidates = extractCandidates(
        roi,
        colorWork
    );

    if (candidates.empty())
    {
        result.defect = false;
        result.ok = true;
        result.score = 0.05;
        result.message = "未检测到明显试管内异物";

        cv::putText(
            result.resultImage,
            "No worm detected",
            cv::Point(40, 60),
            cv::FONT_HERSHEY_SIMPLEX,
            1.2,
            cv::Scalar(0, 0, 255),
            3
        );

        return result;
    }

    ForeignCandidate best = candidates.front();

    result = drawResult(
        ctx.image,
        cv::Point(roiRect.x, roiRect.y),
        best
    );

    double rawScore = best.score;
    double aspect = best.aspect;
    double theta = best.theta;

    cv::Rect box = result.boxes.empty() ? cv::Rect() : result.boxes.front();

    std::map<std::string, double> colorMetrics =
        analyzeBBoxColor(ctx.image, box);

    double brownRatio = colorMetrics["brown_ratio"];
    double satMean = colorMetrics["sat_mean"];
    double rbMean = colorMetrics["rb_mean"];
    double valMean = colorMetrics["val_mean"];
    double darkRatio = colorMetrics["dark_ratio"];

    bool brownEvidence =
        (brownRatio >= 0.04) ||
        (satMean >= 55.0 && rbMean >= 8.0);

    bool darkLongEvidence =
        aspect >= 4.0 &&
        rawScore >= 450.0 &&
        darkRatio >= 0.65 &&
        valMean <= 180.0;

    double colorScore = std::min(0.25, brownRatio * 1.40);
    colorScore += std::min(0.10, std::max(0.0, satMean - 30.0) / 200.0);
    colorScore += std::min(0.10, std::max(0.0, rbMean) / 160.0);

    double darkScore = 0.0;

    if (darkLongEvidence)
    {
        darkScore += 0.32;
        darkScore += std::min(0.10, (darkRatio - 0.65) * 0.50);
    }

    double shapeScore = std::min(
        0.18,
        std::max(0.0, aspect - 2.0) / 16.0
    );

    double templateScore = std::min(
        0.18,
        rawScore / 1400.0
    );

    double angleScore =
        (18.0 <= theta && theta <= 75.0) ||
        (105.0 <= theta && theta <= 162.0)
        ? 0.08
        : 0.0;

    double score = 0.05;

    score +=
        0.10 +
        colorScore +
        darkScore +
        shapeScore +
        templateScore +
        angleScore;

    if (!brownEvidence && !darkLongEvidence)
    {
        score *= 0.45;
    }

    if (valMean > 210.0 && satMean < 50.0 && brownRatio < 0.03)
    {
        score *= 0.35;
    }

    score = std::min(0.98, std::max(0.0, score));

    result.score = score;

    result.metrics["theta"] = theta;
    result.metrics["aspect"] = aspect;
    result.metrics["raw_score"] = rawScore;
    result.metrics["brown_ratio"] = brownRatio;
    result.metrics["sat_mean"] = satMean;
    result.metrics["rb_mean"] = rbMean;
    result.metrics["val_mean"] = valMean;
    result.metrics["dark_ratio"] = darkRatio;
    result.metrics["blue_gray_like"] = colorMetrics["blue_gray_like"];

    result.defect = true;
    result.ok = true;
    result.message = "检测到试管内异物";

    return result;
}



