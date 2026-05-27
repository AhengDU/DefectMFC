#include "pch.h"
#include "DefectEngine.h"

#include "CapGapDetector.h"
#include "DarkSpotDetector.h"
#include "ForeignObjectDetector.h"
#include "ImageContext.h"
#include "RuleClassifier.h"
#include "WallBlackPointDetector.h"

#include <opencv2/opencv.hpp>

namespace
{
    const double UNKNOWN_THRESHOLD = 0.35;
}

DetectionResult DefectEngine::buildNormalResult(
    const cv::Mat& image
)
{
    DetectionResult result;
    result.typeId = "00";
    result.typeName = "无瑕疵";
    result.score = 0.0;
    result.defect = false;
    result.ok = true;
    result.message = "未检测到可靠瑕疵";
    result.resultImage = image.clone();

    cv::putText(
        result.resultImage,
        "NO DEFECT",
        cv::Point(30, 80),
        cv::FONT_HERSHEY_SIMPLEX,
        1.2,
        cv::Scalar(0, 255, 0),
        3
    );

    return result;
}

DetectionResult DefectEngine::buildUnknownResult(
    const cv::Mat& image,
    const DetectionResult& bestOriginal
)
{
    DetectionResult result;
    result.typeId = "unknown";
    result.typeName = "无法确定类别";
    result.score = bestOriginal.score;
    result.defect = false;
    result.ok = false;
    result.message = "检测到可疑响应，但置信度不足，无法稳定判断类别";
    result.resultImage = image.clone();

    cv::putText(
        result.resultImage,
        "UNKNOWN TYPE",
        cv::Point(30, 80),
        cv::FONT_HERSHEY_SIMPLEX,
        1.2,
        cv::Scalar(0, 0, 255),
        3
    );

    result.metrics["best_original_score"] = bestOriginal.score;

    return result;
}

DetectionResult DefectEngine::detectImage(
    const std::string& imagePath,
    const std::string& forceType
)
{
    DetectionResult errorResult;

    cv::Mat image = cv::imread(imagePath);

    if (image.empty())
    {
        errorResult.typeId = "error";
        errorResult.typeName = "图像读取失败";
        errorResult.score = 0.0;
        errorResult.defect = false;
        errorResult.ok = false;
        errorResult.message = "无法读取图像，请检查图片路径";
        return errorResult;
    }

    ImageContext ctx;
    ctx.imagePath = imagePath;
    ctx.image = image;
    cv::cvtColor(ctx.image, ctx.gray, cv::COLOR_BGR2GRAY);

    CapGapDetector detector01;
    DarkSpotDetector detector02;
    ForeignObjectDetector detector03;
    WallBlackPointDetector detector04;

    if (forceType == "01")
    {
        return detector01.detect(ctx);
    }

    if (forceType == "02")
    {
        return detector02.detect(ctx);
    }

    if (forceType == "03")
    {
        return detector03.detect(ctx);
    }

    if (forceType == "04")
    {
        return detector04.detect(ctx);
    }

    std::map<std::string, DetectionResult> allResults;

    allResults["01"] = detector01.detect(ctx);
    allResults["02"] = detector02.detect(ctx);
    allResults["03"] = detector03.detect(ctx);
    allResults["04"] = detector04.detect(ctx);

    RuleClassifier classifier;
    std::string bestType = classifier.choose(allResults);

    if (bestType == "00")
    {
        return buildNormalResult(image);
    }

    DetectionResult bestResult = allResults[bestType];

    if (bestResult.score < UNKNOWN_THRESHOLD)
    {
        return buildUnknownResult(image, bestResult);
    }

    return bestResult;
}
