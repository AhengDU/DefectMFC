#include "pch.h"
#include "DarkSpotDetector.h"

#include <algorithm>
#include<cmath>
#include <stdexcept>
#include <cmath>
#include <iostream>

namespace
{
	const int SHOW_W = 900;
	const int SHOW_H = 600;

	const cv::Scalar BLUE_LOWER(105, 150, 80);
	const cv::Scalar BLUE_UPPER(135, 255, 255);

    const double ANGLE_TOL = 10.0;
    const double RANGE_RATIO = 0.12;

    const double R_LOW_PCT = 10.0;
    const double R_HIGH_PCT = 90.0;

    const double RIGHT_PAD_RATIO = 0.012;
    const double LEFT_PAD_RATIO = 0.002;
    const double LEFT_SHRINK_RATIO = 0.020;

    const double TOP_PAD_RATIO = 0.06;
    const double BOTTOM_PAD_RATIO = 0.06;

    const cv::Scalar BROWN_LOWER(5, 80, 30);
    const cv::Scalar BROWN_UPPER(30, 255, 180);

    const double DEFECT_AREA_MIN = 15.0;
    const double DEFECT_AREA_MAX = 1000.0;

    const int DEFECT_BOX_PAD = 6;

    const bool USE_INNER_TUBE_MASK = false;
    const int INNER_ERODE_SIZE = 7;

}

double DarkSpotDetector::angleDiff(double a, double b)
{
    double d = std::abs(a - b);
    return std::min(d, 180.0 - d);
}

void DarkSpotDetector::fitBlueAxis(
    const cv::Mat& image,
    cv::Point2f& center,
    cv::Point2f& d,
    cv::Point2f& n,
    double& tBlueMin,
    double& tBlueMax,
    double& r0,
    double& mainAngle
)
{
    cv::Mat hsv;
    cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);

    cv::Mat blueMask;
    cv::inRange(hsv, BLUE_LOWER, BLUE_UPPER, blueMask);

    cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE,
        cv::Size(3, 3)
    );

    cv::morphologyEx(
        blueMask,
        blueMask,
        cv::MORPH_OPEN,
        kernel,
        cv::Point(-1, -1),
        1
    );

    std::vector<cv::Point> points;
    cv::findNonZero(blueMask, points);

    if (points.size() < 100)
    {
        throw std::runtime_error("蓝色中心线像素太少，无法拟合试管方向");
    }

    cv::Vec4f line;
    cv::fitLine(
        points,
        line,
        cv::DIST_L2,
        0,
        0.01,
        0.01
    );

    float vx = line[0];
    float vy = line[1];
    float x0 = line[2];
    float y0 = line[3];

    center = cv::Point2f(x0, y0);

    d = cv::Point2f(vx, vy);

    float norm = std::sqrt(d.x * d.x + d.y * d.y);
    d.x /= norm;
    d.y /= norm;

    if (d.y < 0)
    {
        d.x = -d.x;
        d.y = -d.y;
    }

    n = cv::Point2f(-d.y, d.x);

    std::vector<double> tValues;
    std::vector<double> rValues;

    tValues.reserve(points.size());
    rValues.reserve(points.size());

    for (const auto& p : points)
    {
        cv::Point2f q(
            static_cast<float>(p.x - center.x),
            static_cast<float>(p.y - center.y)
        );

        double t = q.x * d.x + q.y * d.y;
        double r = q.x * n.x + q.y * n.y;

        tValues.push_back(t);
        rValues.push_back(r);
    }

    std::sort(tValues.begin(), tValues.end());
    std::sort(rValues.begin(), rValues.end());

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

    tBlueMin = percentile(tValues, 1.0);
    tBlueMax = percentile(tValues, 99.0);
    r0 = percentile(rValues, 50.0);

    mainAngle = std::atan2(d.y, d.x) * 180.0 / CV_PI;
    mainAngle = std::fmod(mainAngle + 180.0, 180.0);
}

void DarkSpotDetector::detectTubeMask(
    const cv::Mat& image,
    cv::Mat& tubeMask,
    std::vector<cv::Point>& tubePoly
)
{
    int h = image.rows;
    int w = image.cols;
    int minSize = std::min(h, w);

    cv::Point2f center;
    cv::Point2f d;
    cv::Point2f n;
    double tBlueMin = 0.0;
    double tBlueMax = 0.0;
    double r0 = 0.0;
    double mainAngle = 0.0;

    fitBlueAxis(
        image,
        center,
        d,
        n,
        tBlueMin,
        tBlueMax,
        r0,
        mainAngle
    );

    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(
        2.0,
        cv::Size(8, 8)
    );

    cv::Mat grayEnhanced;
    clahe->apply(gray, grayEnhanced);

    cv::Mat blur;
    cv::GaussianBlur(grayEnhanced, blur, cv::Size(5, 5), 0);

    cv::Mat edge;
    cv::Canny(blur, edge, 50, 140);

    cv::Mat kernelClose = cv::getStructuringElement(
        cv::MORPH_RECT,
        cv::Size(3, 3)
    );

    cv::Mat edgeClose;
    cv::morphologyEx(
        edge,
        edgeClose,
        cv::MORPH_CLOSE,
        kernelClose,
        cv::Point(-1, -1),
        1
    );

    int minLineLength = std::max(80, static_cast<int>(minSize * 0.08));
    int maxLineGap = std::max(20, static_cast<int>(minSize * 0.02));

    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(
        edgeClose,
        lines,
        1,
        CV_PI / 180.0,
        80,
        minLineLength,
        maxLineGap
    );

    std::vector<double> selectedR;

    double maxRRange = minSize * RANGE_RATIO;
    double tMargin = minSize * 0.05;

    for (const auto& line : lines)
    {
        int x1 = line[0];
        int y1 = line[1];
        int x2 = line[2];
        int y2 = line[3];

        double dx = x2 - x1;
        double dy = y2 - y1;

        double length = std::hypot(dx, dy);

        if (length < minLineLength)
        {
            continue;
        }

        double lineAngle = std::atan2(dy, dx) * 180.0 / CV_PI;
        lineAngle = std::fmod(lineAngle + 180.0, 180.0);

        if (angleDiff(lineAngle, mainAngle) > ANGLE_TOL)
        {
            continue;
        }

        cv::Point2f mid(
            static_cast<float>((x1 + x2) / 2.0),
            static_cast<float>((y1 + y2) / 2.0)
        );

        cv::Point2f qMid(
            mid.x - center.x,
            mid.y - center.y
        );

        double tMid = qMid.x * d.x + qMid.y * d.y;
        double rMid = qMid.x * n.x + qMid.y * n.y;

        if (!(tBlueMin - tMargin <= tMid && tMid <= tBlueMax + tMargin))
        {
            continue;
        }

        if (std::abs(rMid - r0) > maxRRange)
        {
            continue;
        }

        selectedR.push_back(rMid);
    }

    std::sort(selectedR.begin(), selectedR.end());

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

    double rMin = 0.0;
    double rMax = 0.0;

    if (selectedR.size() >= 10)
    {
        rMin = percentile(selectedR, R_LOW_PCT);
        rMax = percentile(selectedR, R_HIGH_PCT);
    }
    else
    {
        double halfWidth = minSize * 0.08;
        rMin = r0 - halfWidth;
        rMax = r0 + halfWidth;

        std::cout << "警告：有效平行边缘线太少，使用默认宽度估计试管范围" << std::endl;
    }

    double tMid = (tBlueMin + tBlueMax) / 2.0;

    cv::Point2f sideMinMidPoint =
        center + d * static_cast<float>(tMid) + n * static_cast<float>(rMin);

    cv::Point2f sideMaxMidPoint =
        center + d * static_cast<float>(tMid) + n * static_cast<float>(rMax);

    std::string leftSide;

    if (sideMinMidPoint.x < sideMaxMidPoint.x)
    {
        leftSide = "r_min";
    }
    else
    {
        leftSide = "r_max";
    }

    double rightPad = minSize * RIGHT_PAD_RATIO;
    double leftPad = minSize * LEFT_PAD_RATIO;
    double leftShrink = minSize * LEFT_SHRINK_RATIO;

    if (leftSide == "r_min")
    {
        rMin = rMin - leftPad + leftShrink;
        rMax = rMax + rightPad;
    }
    else
    {
        rMin = rMin - rightPad;
        rMax = rMax + leftPad - leftShrink;
    }

    double minWidth = minSize * 0.035;

    if (rMax - rMin < minWidth)
    {
        double rCenter = (rMin + rMax) / 2.0;
        rMin = rCenter - minWidth / 2.0;
        rMax = rCenter + minWidth / 2.0;
    }

    double tMin = tBlueMin - minSize * TOP_PAD_RATIO;
    double tMax = tBlueMax + minSize * BOTTOM_PAD_RATIO;

    cv::Point2f p1f =
        center + d * static_cast<float>(tMin) + n * static_cast<float>(rMin);

    cv::Point2f p2f =
        center + d * static_cast<float>(tMax) + n * static_cast<float>(rMin);

    cv::Point2f p3f =
        center + d * static_cast<float>(tMax) + n * static_cast<float>(rMax);

    cv::Point2f p4f =
        center + d * static_cast<float>(tMin) + n * static_cast<float>(rMax);

    auto clampPoint = [w, h](const cv::Point2f& p) -> cv::Point
        {
            int x = std::max(0, std::min(w - 1, static_cast<int>(std::round(p.x))));
            int y = std::max(0, std::min(h - 1, static_cast<int>(std::round(p.y))));
            return cv::Point(x, y);
        };

    tubePoly.clear();
    tubePoly.push_back(clampPoint(p1f));
    tubePoly.push_back(clampPoint(p2f));
    tubePoly.push_back(clampPoint(p3f));
    tubePoly.push_back(clampPoint(p4f));

    tubeMask = cv::Mat::zeros(h, w, CV_8UC1);

    std::vector<std::vector<cv::Point>> polys;
    polys.push_back(tubePoly);

    cv::fillPoly(tubeMask, polys, cv::Scalar(255));

    std::cout << "试管范围四个角点：" << std::endl;
    for (const auto& p : tubePoly)
    {
        std::cout << p << std::endl;
    }
}

void DarkSpotDetector::buildDefectMask(
    const cv::Mat& image,
    cv::Mat& defectMask,
    cv::Mat& brownMask
)
{
    cv::Mat lab;
    cv::cvtColor(image, lab, cv::COLOR_BGR2Lab);

    std::vector<cv::Mat> labChannels;
    cv::split(lab, labChannels);

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(
        3.0,
        cv::Size(8, 8)
    );

    cv::Mat lEnhanced;
    clahe->apply(labChannels[0], lEnhanced);

    labChannels[0] = lEnhanced;

    cv::Mat labEnhanced;
    cv::merge(labChannels, labEnhanced);

    cv::Mat imageEnhanced;
    cv::cvtColor(labEnhanced, imageEnhanced, cv::COLOR_Lab2BGR);

    cv::Mat hsv;
    cv::cvtColor(imageEnhanced, hsv, cv::COLOR_BGR2HSV);

    cv::inRange(hsv, BROWN_LOWER, BROWN_UPPER, brownMask);

    cv::Mat kernelOpen = cv::getStructuringElement(
        cv::MORPH_ELLIPSE,
        cv::Size(3, 3)
    );

    cv::Mat maskOpen;
    cv::morphologyEx(
        brownMask,
        maskOpen,
        cv::MORPH_OPEN,
        kernelOpen,
        cv::Point(-1, -1),
        1
    );

    cv::Mat kernelClose = cv::getStructuringElement(
        cv::MORPH_ELLIPSE,
        cv::Size(7, 7)
    );

    cv::Mat maskClose;
    cv::morphologyEx(
        maskOpen,
        maskClose,
        cv::MORPH_CLOSE,
        kernelClose,
        cv::Point(-1, -1),
        2
    );

    cv::Mat kernelDilate = cv::getStructuringElement(
        cv::MORPH_ELLIPSE,
        cv::Size(5, 5)
    );

    cv::dilate(
        maskClose,
        defectMask,
        kernelDilate,
        cv::Point(-1, -1),
        2
    );
}

std::vector<DefectSpot> DarkSpotDetector::extractDarkSpots(
    const cv::Mat& image,
    const cv::Mat& defectMaskRoi
)
{
    int h = image.rows;
    int w = image.cols;

    std::vector<std::vector<cv::Point>> contours;

    cv::findContours(
        defectMaskRoi,
        contours,
        cv::RETR_EXTERNAL,
        cv::CHAIN_APPROX_SIMPLE
    );

    std::vector<DefectSpot> spots;

    for (const auto& contour : contours)
    {
        double area = cv::contourArea(contour);

        if (area < DEFECT_AREA_MIN || area > DEFECT_AREA_MAX)
        {
            continue;
        }

        cv::Rect rect = cv::boundingRect(contour);

        int x1 = std::max(rect.x - DEFECT_BOX_PAD, 0);
        int y1 = std::max(rect.y - DEFECT_BOX_PAD, 0);
        int x2 = std::min(rect.x + rect.width + DEFECT_BOX_PAD, w - 1);
        int y2 = std::min(rect.y + rect.height + DEFECT_BOX_PAD, h - 1);

        cv::Moments moments = cv::moments(contour);

        int cx = 0;
        int cy = 0;

        if (moments.m00 != 0)
        {
            cx = static_cast<int>(moments.m10 / moments.m00);
            cy = static_cast<int>(moments.m01 / moments.m00);
        }
        else
        {
            cx = static_cast<int>((x1 + x2) / 2);
            cy = static_cast<int>((y1 + y2) / 2);
        }

        int bw = rect.width;
        int bh = rect.height;

        double aspect = static_cast<double>(std::max(bw, bh)) /
            std::max(1, std::min(bw, bh));

        DefectSpot spot;
        spot.box = cv::Rect(
            x1,
            y1,
            x2 - x1,
            y2 - y1
        );
        spot.center = cv::Point(cx, cy);
        spot.area = area;
        spot.aspect = aspect;

        spots.push_back(spot);
    }

    std::sort(
        spots.begin(),
        spots.end(),
        [](const DefectSpot& a, const DefectSpot& b)
        {
            if (a.area != b.area)
            {
                return a.area > b.area;
            }

            return a.aspect < b.aspect;
        }
    );

    return spots;

}

DetectionResult DarkSpotDetector::detect(const ImageContext& ctx, bool debug)
{
    DetectionResult result;
    result.typeId = "02";
    result.typeName = "试管暗斑";
    result.resultImage = ctx.image.clone();

    cv::Mat tubeMask;
    std::vector<cv::Point> tubePoly;

    cv::Mat defectMask;
    cv::Mat brownMask;

    try
    {
        detectTubeMask(ctx.image.clone(), tubeMask, tubePoly);
        buildDefectMask(ctx.image.clone(), defectMask, brownMask);
    }
    catch (const std::exception& e)
    {
        result.score = 0.0;
        result.defect = false;
        result.ok = false;
        result.message = std::string("02检测失败：") + e.what();
        result.resultImage = ctx.image.clone();
        return result;
    }

    cv::Mat validTubeMask;

    if (USE_INNER_TUBE_MASK)
    {
        cv::Mat kernel = cv::getStructuringElement(
            cv::MORPH_ELLIPSE,
            cv::Size(INNER_ERODE_SIZE, INNER_ERODE_SIZE)
        );

        cv::erode(
            tubeMask,
            validTubeMask,
            kernel,
            cv::Point(-1, -1),
            1
        );
    }
    else
    {
        validTubeMask = tubeMask;
    }

    cv::Mat defectMaskRoi;

    cv::bitwise_and(
        defectMask,
        defectMask,
        defectMaskRoi,
        validTubeMask
    );

    std::vector<DefectSpot> spots = extractDarkSpots(
        ctx.image,
        defectMaskRoi
    );

    result.resultImage = ctx.image.clone();

    for (size_t i = 0; i < spots.size(); ++i)
    {
        const DefectSpot& spot = spots[i];

        result.boxes.push_back(spot.box);
        result.centers.push_back(spot.center);
        result.spots.push_back(spot);

        cv::rectangle(
            result.resultImage,
            spot.box,
            cv::Scalar(0, 255, 0),
            2
        );

        cv::circle(
            result.resultImage,
            spot.center,
            3,
            cv::Scalar(0, 255, 0),
            -1
        );

        int textX = std::min(
            spot.box.x + spot.box.width + 5,
            ctx.image.cols - 250
        );

        int textY = std::max(
            spot.box.y - 6,
            25
        );

        std::string text = "spot" + std::to_string(i + 1) +
            " (" + std::to_string(spot.center.x) +
            "," + std::to_string(spot.center.y) + ")";

        cv::putText(
            result.resultImage,
            text,
            cv::Point(textX, textY),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(0, 255, 0),
            2
        );
    }

    result.defect = !spots.empty();

    if (!result.defect)
    {
        cv::putText(
            result.resultImage,
            "No dark spot",
            cv::Point(30, 80),
            cv::FONT_HERSHEY_SIMPLEX,
            1.0,
            cv::Scalar(0, 255, 0),
            2
        );
    }

    double totalArea = 0.0;
    int pointLike = 0;

    for (const auto& spot : spots)
    {
        totalArea += spot.area;

        if (spot.aspect <= 3.0)
        {
            pointLike++;
        }
    }

    double score = 0.05;

    if (cv::countNonZero(tubeMask) > 2000)
    {
        score += 0.10;
    }

    if (result.defect)
    {
        score += 0.25 + std::min(0.35, 0.12 * static_cast<double>(spots.size()));
        score += std::min(0.20, totalArea / 1500.0);

        double pointLikeRatio = static_cast<double>(pointLike) /
            std::max(1, static_cast<int>(spots.size()));

        score += std::min(0.10, pointLikeRatio * 0.10);
    }

    result.score = std::min(0.98, score);

    if (result.defect)
    {
        result.message = "检测到 " + std::to_string(spots.size()) + " 个试管暗斑";
    }
    else
    {
        result.message = "未检测到明显试管暗斑";
    }

    result.metrics["count"] = static_cast<double>(spots.size());
    result.metrics["total_area"] = totalArea;
    result.metrics["tube_mask_pixels"] = static_cast<double>(cv::countNonZero(tubeMask));

    result.ok = true;

    return result;
}