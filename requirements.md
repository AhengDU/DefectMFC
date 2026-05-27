# Requirements

## Development Environment

- Windows 10 or later
- Visual Studio 2022
- MSVC toolset v143
- Windows 10 SDK
- MFC for C++ desktop development

## C++ Dependencies

- OpenCV 4.x for Windows

The project includes OpenCV headers through source includes such as:

```cpp
#include <opencv2/opencv.hpp>
```

For x64 configurations, `DefectMFC/DefectMFC.vcxproj` imports:

```xml
<Import Project="D:\OpenCV\Opencv.props" />
```

If OpenCV is installed somewhere else, edit the project property sheet reference or create your own `Opencv.props` with the correct include directories, library directories, and linker inputs.

Typical OpenCV property-sheet settings include:

- C/C++ additional include directories: `...\opencv\build\include`
- Linker additional library directories: `...\opencv\build\x64\vc16\lib` or the matching Visual Studio toolchain folder
- Linker additional dependencies: the appropriate OpenCV `.lib` files for your installed version
- Runtime DLL path: add the OpenCV `bin` directory to `PATH`, or copy required DLLs next to the built executable

## Excluded From Version Control

- Visual Studio cache files such as `.vs/`, `*.user`, and `*.aps`
- Build outputs such as `x64/`, `Debug/`, `Release/`, `.exe`, `.dll`, `.pdb`, and `.obj`
- Data, input images, datasets, generated outputs, and result folders
