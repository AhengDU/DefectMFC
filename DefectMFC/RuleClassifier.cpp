#include "pch.h"
#include "RuleClassifier.h"

#include <algorithm>

bool RuleClassifier::hasReliableDarkSpot(const DetectionResult* result)
{
    if (result == nullptr || !result->ok || !result->defect)
    {
        return false;
    }

    for (const auto& spot : result->spots)
    {
        if (spot.area >= 40.0 && spot.aspect <= 2.5)
        {
            return true;
        }
    }

    return result->score >= 0.62;
}

bool RuleClassifier::hasReliableForeignObject(const DetectionResult* result)
{
    if (result == nullptr || !result->ok || !result->defect)
    {
        return false;
    }

    auto getMetric = [&](const std::string& key, double defaultValue) -> double
        {
            auto it = result->metrics.find(key);
            if (it == result->metrics.end())
            {
                return defaultValue;
            }
            return it->second;
        };

    double aspect = getMetric("aspect", 0.0);
    double rawScore = getMetric("raw_score", 0.0);
    double theta = getMetric("theta", 0.0);

    bool angleOk =
        (18.0 <= theta && theta <= 75.0) ||
        (105.0 <= theta && theta <= 162.0);

    bool shapeEvidence =
        aspect >= 2.0 &&
        rawScore >= 80.0 &&
        angleOk;

    return shapeEvidence && result->score >= 0.25;
}

bool RuleClassifier::hasReliableWallBlackPoint(const DetectionResult* result)
{
    if (result == nullptr || !result->ok || !result->defect)
    {
        return false;
    }

    auto getMetric = [&](const std::string& key, double defaultValue) -> double
        {
            auto it = result->metrics.find(key);
            if (it == result->metrics.end())
            {
                return defaultValue;
            }
            return it->second;
        };

    int count = static_cast<int>(getMetric("count", 0.0));
    double avgContrast = getMetric("avg_contrast", 0.0);
    double totalArea = getMetric("total_area", 0.0);
    int validBlackCount = static_cast<int>(getMetric("valid_black_count", 0.0));

    return result->score >= 0.50 &&
        count >= 2 &&
        validBlackCount >= 2 &&
        totalArea >= 70.0 &&
        avgContrast >= 22.0;
}

std::string RuleClassifier::choose(
    const std::map<std::string, DetectionResult>& allResults
)
{
    auto findResult = [&](const std::string& typeId) -> const DetectionResult*
        {
            auto it = allResults.find(typeId);
            if (it == allResults.end())
            {
                return nullptr;
            }

            return &(it->second);
        };

    const DetectionResult* r01 = findResult("01");
    const DetectionResult* r02 = findResult("02");
    const DetectionResult* r03 = findResult("03");
    const DetectionResult* r04 = findResult("04");

    if (r01 != nullptr && r01->ok && r01->defect && r01->score >= 0.55)
    {
        return "01";
    }

    if (hasReliableDarkSpot(r02))
    {
        return "02";
    }

    if (hasReliableForeignObject(r03))
    {
        return "03";
    }

    if (hasReliableWallBlackPoint(r04))
    {
        return "04";
    }

    return "00";
}