# DefectMFC

DefectMFC is a Visual Studio MFC desktop application for image defect detection. It uses OpenCV-based rule detectors to classify and visualize several defect categories in imported images.

## Features

- MFC dialog UI for opening BMP/JPG/PNG images.
- Original image and detection result preview panes.
- Detection engine with separate detectors for:
  - cap gap defects
  - dark spot defects
  - foreign object defects
  - wall black point defects
- Rule-based classifier that selects the most reliable detection result.
- Detection summary fields for category, confidence, defect count, and message.

## Project Structure

```text
DefectMFC.sln
DefectMFC/
  DefectMFC.vcxproj
  DefectMFCDlg.cpp/.h
  DefectEngine.cpp/.h
  *Detector.cpp/.h
  RuleClassifier.cpp/.h
  DetectionResult.h
  res/
```

## Requirements

See [requirements.md](requirements.md) for the development environment and library dependencies.

## Build

1. Install Visual Studio 2022 with the Desktop development with C++ workload and MFC components.
2. Install OpenCV for Windows.
3. Configure the OpenCV include/library paths. The current project references a local property sheet at `D:\OpenCV\Opencv.props` for x64 builds; update or replace it if your OpenCV path is different.
4. Open `DefectMFC.sln` in Visual Studio.
5. Build `Debug|x64` or `Release|x64`.

## Usage

1. Start the application.
2. Click the open-image button and select a BMP, JPG, or PNG image.
3. Click the detect button.
4. Review the result image, defect type, confidence, count, and message.

## Repository Notes

This repository intentionally excludes local IDE metadata, build outputs, test images, datasets, and generated detection results.
