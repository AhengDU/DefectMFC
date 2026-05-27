#pragma once

#include "DetectionResult.h"

#include <map>
#include <string>

class RuleClassifier
{
public:
    std::string choose(
        const std::map<std::string, DetectionResult>& allResults
    );

private:
    bool hasReliableDarkSpot(const DetectionResult* result);
    bool hasReliableForeignObject(const DetectionResult* result);
    bool hasReliableWallBlackPoint(const DetectionResult* result);
};
