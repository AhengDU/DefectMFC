#include "pch.h"
#include "WallBlackPointDetector.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace
{
    const int BLUE_CORE_TH = 30;
    const int MIN_CORE_GRAY = 35;

    const double SEARCH_D_MIN = -60.0;
    const double SEARCH_D_MAX = -3.0;

    const double SEARCH_T0 = 0.48;
    const double SEARCH_T1 = 0.62;

    const int BLACKHAT_TH = 12;
    const int DARK_DIFF_TH = 18;
    const int MAX_PIXEL_GRAY = 170;
    const int MAX_COMPONENT_MEAN_GRAY = 160;
    const int MIN_LOCAL_CONTRAST = 12;

    const int AREA_MIN = 2;
    const int AREA_MAX = 150;
    const double MAX_ASPECT = 3.5;
    const double MERGE_DISTANCE = 16.0;
}

cv::Mat WallBlackPointDetector::normalize8U(const cv::Mat& src)
{
    cv::Mat srcFloat;
    src.convertTo(srcFloat, CV_32F);

    cv::Mat normalized;
    cv::normalize(srcFloat, normalized, 0, 255, cv::NORM_MINMAX);

    cv::Mat dst;
    normalized.convertTo(dst, CV_8U);

    return dst;
}

cv::Mat WallBlackPointDetector::chooseTubeComponent(
    const cv::Mat& mask,
    int minArea
)
{
    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;

    int num = cv::connectedComponentsWithStats(
        mask,
        labels,
        stats,
        centroids,
        8,
        CV_32S
    );

    int bestLabel = -1;
    int bestArea = 0;

    for (int i = 1; i < num; ++i)
    {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);

        if (area >= minArea && area > bestArea)
        {
            bestArea = area;
            bestLabel = i;
        }
    }

    cv::Mat component = cv::Mat::zeros(mask.size(), CV_8UC1);

    if (bestLabel < 0)
    {
        return component;
    }

    component.setTo(255, labels == bestLabel);

    return component;
}

void WallBlackPointDetector::calcAxisFromMask(
    const cv::Mat& mask,
    cv::Point2d& center,
    cv::Point2d& axis,
    cv::Point2d& normal,
    double& tMin,
    double& tMax,
    double& coreHalfWidth
)
{
    std::vector<cv::Point> points;
    cv::findNonZero(mask, points);

    if (points.size() < 10)
    {
        throw std::runtime_error("试管核心区域太少，无法计算轴线");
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

    axis = cv::Point2d(line[0], line[1]);

    double normAxis = std::sqrt(axis.x * axis.x + axis.y * axis.y);

    if (normAxis <= 1e-6)
    {
        throw std::runtime_error("试管轴线计算失败");
    }

    axis.x /= normAxis;
    axis.y /= normAxis;

    if (axis.x < 0)
    {
        axis.x = -axis.x;
        axis.y = -axis.y;
    }

    normal = cv::Point2d(-axis.y, axis.x);

    cv::Moments m = cv::moments(mask, true);

    if (std::abs(m.m00) <= 1e-6)
    {
        throw std::runtime_error("试管核心区域矩计算失败");
    }

    center = cv::Point2d(
        m.m10 / m.m00,
        m.m01 / m.m00
    );

    std::vector<double> tValues;
    std::vector<double> dValues;

    tValues.reserve(points.size());
    dValues.reserve(points.size());

    for (const auto& p : points)
    {
        double qx = p.x - center.x;
        double qy = p.y - center.y;

        double t = qx * axis.x + qy * axis.y;
        double d = qx * normal.x + qy * normal.y;

        tValues.push_back(t);
        dValues.push_back(std::abs(d));
    }

    std::sort(tValues.begin(), tValues.end());
    std::sort(dValues.begin(), dValues.end());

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

            return values[idx0] * (1.0 - weight) +
                values[idx1] * weight;
        };

    tMin = percentile(tValues, 1.0);
    tMax = percentile(tValues, 99.0);
    coreHalfWidth = percentile(dValues, 95.0);
}

double WallBlackPointDetector::localContrast(
    const cv::Mat& gray,
    const cv::Mat& searchMask,
    double cx,
    double cy,
    double compMean,
    int outer,
    int inner
)
{
    int h = gray.rows;
    int w = gray.cols;

    int x1 = std::max(0, static_cast<int>(std::round(cx)) - outer);
    int y1 = std::max(0, static_cast<int>(std::round(cy)) - outer);
    int x2 = std::min(w - 1, static_cast<int>(std::round(cx)) + outer);
    int y2 = std::min(h - 1, static_cast<int>(std::round(cy)) + outer);

    if (x2 <= x1 || y2 <= y1)
    {
        return 0.0;
    }

    cv::Rect outerRect(
        x1,
        y1,
        x2 - x1 + 1,
        y2 - y1 + 1
    );

    cv::Mat roiGray = gray(outerRect);
    cv::Mat roiMask = searchMask(outerRect).clone();

    int cxLocal = static_cast<int>(std::round(cx)) - x1;
    int cyLocal = static_cast<int>(std::round(cy)) - y1;

    cv::circle(
        roiMask,
        cv::Point(cxLocal, cyLocal),
        inner,
        cv::Scalar(0),
        -1
    );

    double bgMean = cv::mean(roiGray, roiMask)[0];

    return bgMean - compMean;
}

std::vector<WallBlackCandidate> WallBlackPointDetector::mergeCloseCandidates(
    const std::vector<WallBlackCandidate>& candidates,
    double distTh
)
{
    std::vector<WallBlackCandidate> merged;
    std::vector<bool> used(candidates.size(), false);

    for (size_t i = 0; i < candidates.size(); ++i)
    {
        if (used[i])
        {
            continue;
        }

        WallBlackCandidate current = candidates[i];
        used[i] = true;

        double sumCx = current.cx * current.area;
        double sumCy = current.cy * current.area;
        int sumArea = current.area;

        int minX = current.x;
        int minY = current.y;
        int maxX = current.x + current.w;
        int maxY = current.y + current.h;

        double contrastSum = current.contrast * current.area;
        double meanGraySum = current.meanGray * current.area;
        double aspectMax = current.aspect;

        for (size_t j = i + 1; j < candidates.size(); ++j)
        {
            if (used[j])
            {
                continue;
            }

            double dx = candidates[j].cx - current.cx;
            double dy = candidates[j].cy - current.cy;
            double dist = std::sqrt(dx * dx + dy * dy);

            if (dist <= distTh)
            {
                used[j] = true;

                sumCx += candidates[j].cx * candidates[j].area;
                sumCy += candidates[j].cy * candidates[j].area;
                sumArea += candidates[j].area;

                minX = std::min(minX, candidates[j].x);
                minY = std::min(minY, candidates[j].y);
                maxX = std::max(maxX, candidates[j].x + candidates[j].w);
                maxY = std::max(maxY, candidates[j].y + candidates[j].h);

                contrastSum += candidates[j].contrast * candidates[j].area;
                meanGraySum += candidates[j].meanGray * candidates[j].area;
                aspectMax = std::max(aspectMax, candidates[j].aspect);
            }
        }

        WallBlackCandidate out;
        out.area = std::max(1, sumArea);
        out.cx = sumCx / out.area;
        out.cy = sumCy / out.area;
        out.x = minX;
        out.y = minY;
        out.w = maxX - minX;
        out.h = maxY - minY;
        out.contrast = contrastSum / out.area;
        out.meanGray = meanGraySum / out.area;
        out.aspect = aspectMax;

        merged.push_back(out);
    }

    return merged;
}

DetectionResult WallBlackPointDetector::detect(const ImageContext& ctx, bool debug)
{
    DetectionResult result;
    result.typeId = "04";
    result.typeName = "试管壁外黑点";
    result.resultImage = ctx.image.clone();

    if (ctx.image.empty())
    {
        result.ok = false;
        result.defect = false;
        result.score = 0.0;
        result.message = "04检测失败：图像为空";
        return result;
    }

    try
    {
        cv::Mat img = ctx.image.clone();
        int h = img.rows;
        int w = img.cols;

        cv::Mat gray;
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

        cv::Mat blur;
        cv::GaussianBlur(gray, blur, cv::Size(5, 5), 0);

        cv::Ptr<cv::CLAHE> claheObj = cv::createCLAHE(
            2.0,
            cv::Size(8, 8)
        );

        cv::Mat clahe;
        claheObj->apply(blur, clahe);

        std::vector<cv::Mat> bgr;
        cv::split(img, bgr);

        cv::Mat blueScore;
        cv::subtract(bgr[0], bgr[2], blueScore);

        cv::Mat cond1 = blueScore > BLUE_CORE_TH;
        cv::Mat cond2 = gray > MIN_CORE_GRAY;

        cv::Mat tubeCoreRaw;
        cv::bitwise_and(cond1, cond2, tubeCoreRaw);

        tubeCoreRaw.convertTo(tubeCoreRaw, CV_8U);

        cv::morphologyEx(
            tubeCoreRaw,
            tubeCoreRaw,
            cv::MORPH_OPEN,
            cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)),
            cv::Point(-1, -1),
            1
        );

        cv::Mat tubeCore = chooseTubeComponent(tubeCoreRaw);

        cv::Point2d center;
        cv::Point2d axis;
        cv::Point2d normal;
        double tMin = 0.0;
        double tMax = 0.0;
        double coreHalfWidth = 0.0;

        calcAxisFromMask(
            tubeCore,
            center,
            axis,
            normal,
            tMin,
            tMax,
            coreHalfWidth
        );

        double t0 = tMin + SEARCH_T0 * (tMax - tMin);
        double t1 = tMin + SEARCH_T1 * (tMax - tMin);

        cv::Mat tubeExpand;
        cv::dilate(
            tubeCore,
            tubeExpand,
            cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(95, 95)),
            cv::Point(-1, -1),
            1
        );

        cv::Mat searchMask = cv::Mat::zeros(h, w, CV_8UC1);

        for (int y = 0; y < h; ++y)
        {
            for (int x = 0; x < w; ++x)
            {
                double qx = x - center.x;
                double qy = y - center.y;

                double d = qx * normal.x + qy * normal.y;
                double t = qx * axis.x + qy * axis.y;

                if (d > SEARCH_D_MIN &&
                    d < SEARCH_D_MAX &&
                    t > t0 &&
                    t < t1 &&
                    tubeExpand.at<uchar>(y, x) > 0)
                {
                    searchMask.at<uchar>(y, x) = 255;
                }
            }
        }

        cv::Mat localBg;
        cv::GaussianBlur(
            clahe,
            localBg,
            cv::Size(31, 31),
            0
        );

        cv::Mat darkDiff;
        cv::subtract(localBg, clahe, darkDiff);

        cv::Mat blackhatKernel = cv::getStructuringElement(
            cv::MORPH_ELLIPSE,
            cv::Size(13, 13)
        );

        cv::Mat blackhat;
        cv::morphologyEx(
            clahe,
            blackhat,
            cv::MORPH_BLACKHAT,
            blackhatKernel
        );

        cv::Mat c1 = blackhat > BLACKHAT_TH;
        cv::Mat c2 = darkDiff > DARK_DIFF_TH;
        cv::Mat c3 = gray < MAX_PIXEL_GRAY;
        cv::Mat c4 = blueScore > 10;
        cv::Mat c5 = searchMask > 0;

        cv::Mat candidatePre;
        cv::bitwise_and(c1, c2, candidatePre);
        cv::bitwise_and(candidatePre, c3, candidatePre);
        cv::bitwise_and(candidatePre, c4, candidatePre);
        cv::bitwise_and(candidatePre, c5, candidatePre);

        candidatePre.convertTo(candidatePre, CV_8U);

        cv::Mat candidate;
        cv::morphologyEx(
            candidatePre,
            candidate,
            cv::MORPH_OPEN,
            cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2)),
            cv::Point(-1, -1),
            1
        );

        cv::Mat labels;
        cv::Mat stats;
        cv::Mat centroids;

        int num = cv::connectedComponentsWithStats(
            candidate,
            labels,
            stats,
            centroids,
            8,
            CV_32S
        );

        std::vector<WallBlackCandidate> smallCandidates;

        for (int i = 1; i < num; ++i)
        {
            int area = stats.at<int>(i, cv::CC_STAT_AREA);
            int x = stats.at<int>(i, cv::CC_STAT_LEFT);
            int y = stats.at<int>(i, cv::CC_STAT_TOP);
            int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
            int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);

            if (!(AREA_MIN <= area && area <= AREA_MAX))
            {
                continue;
            }

            double aspect = static_cast<double>(std::max(bw, bh)) /
                std::max(1, std::min(bw, bh));

            if (aspect > MAX_ASPECT)
            {
                continue;
            }

            cv::Mat compMask = labels == i;

            double meanGray = cv::mean(gray, compMask)[0];

            if (meanGray > MAX_COMPONENT_MEAN_GRAY)
            {
                continue;
            }

            double cx = centroids.at<double>(i, 0);
            double cy = centroids.at<double>(i, 1);

            double contrast = localContrast(
                gray,
                searchMask,
                cx,
                cy,
                meanGray
            );

            if (contrast < MIN_LOCAL_CONTRAST)
            {
                continue;
            }

            WallBlackCandidate p;
            p.cx = cx;
            p.cy = cy;
            p.x = x;
            p.y = y;
            p.w = bw;
            p.h = bh;
            p.area = area;
            p.meanGray = meanGray;
            p.contrast = contrast;
            p.aspect = aspect;

            smallCandidates.push_back(p);
        }

        std::vector<WallBlackCandidate> finalDefects =
            mergeCloseCandidates(smallCandidates, MERGE_DISTANCE);

        cv::Mat output = img.clone();

        for (size_t i = 0; i < finalDefects.size(); ++i)
        {
            const WallBlackCandidate& p = finalDefects[i];

            int cx = static_cast<int>(std::round(p.cx));
            int cy = static_cast<int>(std::round(p.cy));

            int x1 = std::max(0, p.x);
            int y1 = std::max(0, p.y);
            int x2 = std::min(w - 1, p.x + p.w);
            int y2 = std::min(h - 1, p.y + p.h);

            result.boxes.push_back(cv::Rect(
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ));

            result.centers.push_back(cv::Point(cx, cy));

            int radius = std::max(
                10,
                static_cast<int>(std::max(p.w, p.h) / 2.0 + 8)
            );

            cv::circle(
                output,
                cv::Point(cx, cy),
                radius,
                cv::Scalar(0, 0, 255),
                2
            );

            std::string text =
                "black" + std::to_string(i + 1) +
                " (" + std::to_string(cx) +
                "," + std::to_string(cy) + ")";

            cv::putText(
                output,
                text,
                cv::Point(
                    std::min(cx + 10, w - 260),
                    std::max(30, cy - 10)
                ),
                cv::FONT_HERSHEY_SIMPLEX,
                0.55,
                cv::Scalar(0, 0, 255),
                2
            );
        }

        bool defect = !finalDefects.empty();

        if (!defect)
        {
            cv::putText(
                output,
                "No wall black point",
                cv::Point(30, 80),
                cv::FONT_HERSHEY_SIMPLEX,
                1.0,
                cv::Scalar(0, 255, 0),
                2
            );
        }

        double avgContrast = 0.0;
        double totalArea = 0.0;
        int validBlackCount = 0;
        int tinyCount = 0;

        if (!finalDefects.empty())
        {
            double contrastSum = 0.0;

            for (const auto& p : finalDefects)
            {
                contrastSum += p.contrast;
                totalArea += p.area;

                if (p.area >= 12 && p.contrast >= 20)
                {
                    validBlackCount++;
                }

                if (p.area < 8)
                {
                    tinyCount++;
                }
            }

            avgContrast = contrastSum / finalDefects.size();
        }

        double score = 0.05;

        if (cv::countNonZero(tubeCore) > 2000)
        {
            score += 0.10;
        }

        if (defect)
        {
            score += std::min(0.45, 0.13 * validBlackCount);
            score += std::min(0.20, totalArea / 200.0);
            score += std::min(0.15, avgContrast / 100.0);

            if (validBlackCount < 2)
            {
                score = std::min(score, 0.32);
            }

            if (totalArea < 60)
            {
                score = std::min(score, 0.38);
            }

            if (finalDefects.size() <= 2 && tinyCount >= 1)
            {
                score = std::min(score, 0.30);
            }
        }

        score = std::min(0.98, std::max(0.0, score));

        result.resultImage = output;
        result.defect = defect;
        result.ok = true;
        result.score = score;
        result.message = defect
            ? "检测到 " + std::to_string(finalDefects.size()) + " 处试管壁外黑点"
            : "未检测到明显试管壁外黑点";

        result.metrics["count"] = static_cast<double>(finalDefects.size());
        result.metrics["avg_contrast"] = avgContrast;
        result.metrics["total_area"] = totalArea;
        result.metrics["valid_black_count"] = static_cast<double>(validBlackCount);

        return result;
    }
    catch (const std::exception& e)
    {
        result.ok = false;
        result.defect = false;
        result.score = 0.0;
        result.resultImage = ctx.image.clone();
        result.message = std::string("04检测失败：") + e.what();
        return result;
    }
}