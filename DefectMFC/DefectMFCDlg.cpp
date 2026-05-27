
// DefectMFCDlg.cpp: 实现文件
//

#include "pch.h"
#include "framework.h"
#include "DefectMFC.h"
#include "DefectMFCDlg.h"
#include "afxdialogex.h"

#include <algorithm>
#include <atlimage.h>
#include <atlconv.h>

#ifdef _DEBUG
#define new DEBUG_NEW
#endif

namespace
{
	CString StringToCString(const std::string& text)
	{
		if (text.empty())
		{
			return CString();
		}

		int length = MultiByteToWideChar(
			CP_ACP,
			0,
			text.c_str(),
			-1,
			nullptr,
			0
		);

		if (length <= 0)
		{
			return CString(text.c_str());
		}

		CString result;
		wchar_t* buffer = result.GetBuffer(length - 1);

		MultiByteToWideChar(
			CP_ACP,
			0,
			text.c_str(),
			-1,
			buffer,
			length
		);

		result.ReleaseBuffer();
		return result;
	}
}


// 用于应用程序“关于”菜单项的 CAboutDlg 对话框

class CAboutDlg : public CDialogEx
{
public:
	CAboutDlg();

// 对话框数据
#ifdef AFX_DESIGN_TIME
	enum { IDD = IDD_ABOUTBOX };
#endif

	protected:
	virtual void DoDataExchange(CDataExchange* pDX);    // DDX/DDV 支持

// 实现
protected:
	DECLARE_MESSAGE_MAP()
};

CAboutDlg::CAboutDlg() : CDialogEx(IDD_ABOUTBOX)
{
}

void CAboutDlg::DoDataExchange(CDataExchange* pDX)
{
	CDialogEx::DoDataExchange(pDX);
}

BEGIN_MESSAGE_MAP(CAboutDlg, CDialogEx)
END_MESSAGE_MAP()


// CDefectMFCDlg 对话框



CDefectMFCDlg::CDefectMFCDlg(CWnd* pParent /*=nullptr*/)
	: CDialogEx(IDD_DEFECTMFC_DIALOG, pParent)
{
	m_hIcon = AfxGetApp()->LoadIcon(IDR_MAINFRAME);
}

void CDefectMFCDlg::DoDataExchange(CDataExchange* pDX)
{
	CDialogEx::DoDataExchange(pDX);
}

BEGIN_MESSAGE_MAP(CDefectMFCDlg, CDialogEx)
	ON_WM_SYSCOMMAND()
	ON_WM_PAINT()
	ON_WM_QUERYDRAGICON()
	ON_BN_CLICKED(IDC_BTN_OPEN, &CDefectMFCDlg::OnBnClickedBtnOpen)
	ON_BN_CLICKED(IDC_BTN_DETECT, &CDefectMFCDlg::OnBnClickedBtnDetect)
END_MESSAGE_MAP()


// CDefectMFCDlg 消息处理程序

BOOL CDefectMFCDlg::OnInitDialog()
{
	CDialogEx::OnInitDialog();

	// 将“关于...”菜单项添加到系统菜单中。

	// IDM_ABOUTBOX 必须在系统命令范围内。
	ASSERT((IDM_ABOUTBOX & 0xFFF0) == IDM_ABOUTBOX);
	ASSERT(IDM_ABOUTBOX < 0xF000);

	CMenu* pSysMenu = GetSystemMenu(FALSE);
	if (pSysMenu != nullptr)
	{
		BOOL bNameValid;
		CString strAboutMenu;
		bNameValid = strAboutMenu.LoadString(IDS_ABOUTBOX);
		ASSERT(bNameValid);
		if (!strAboutMenu.IsEmpty())
		{
			pSysMenu->AppendMenu(MF_SEPARATOR);
			pSysMenu->AppendMenu(MF_STRING, IDM_ABOUTBOX, strAboutMenu);
		}
	}

	// 设置此对话框的图标。  当应用程序主窗口不是对话框时，框架将自动
	//  执行此操作
	SetIcon(m_hIcon, TRUE);			// 设置大图标
	SetIcon(m_hIcon, FALSE);		// 设置小图标

	// TODO: 在此添加额外的初始化代码

	return TRUE;  // 除非将焦点设置到控件，否则返回 TRUE
}

void CDefectMFCDlg::OnSysCommand(UINT nID, LPARAM lParam)
{
	if ((nID & 0xFFF0) == IDM_ABOUTBOX)
	{
		CAboutDlg dlgAbout;
		dlgAbout.DoModal();
	}
	else
	{
		CDialogEx::OnSysCommand(nID, lParam);
	}
}

// 如果向对话框添加最小化按钮，则需要下面的代码
//  来绘制该图标。  对于使用文档/视图模型的 MFC 应用程序，
//  这将由框架自动完成。

void CDefectMFCDlg::OnPaint()
{
	if (IsIconic())
	{
		CPaintDC dc(this); // 用于绘制的设备上下文

		SendMessage(WM_ICONERASEBKGND, reinterpret_cast<WPARAM>(dc.GetSafeHdc()), 0);

		// 使图标在工作区矩形中居中
		int cxIcon = GetSystemMetrics(SM_CXICON);
		int cyIcon = GetSystemMetrics(SM_CYICON);
		CRect rect;
		GetClientRect(&rect);
		int x = (rect.Width() - cxIcon + 1) / 2;
		int y = (rect.Height() - cyIcon + 1) / 2;

		// 绘制图标
		dc.DrawIcon(x, y, m_hIcon);
	}
	else
	{
		CDialogEx::OnPaint();
	}
}

//当用户拖动最小化窗口时系统调用此函数取得光标
//显示。
HCURSOR CDefectMFCDlg::OnQueryDragIcon()
{
	return static_cast<HCURSOR>(m_hIcon);
}


void CDefectMFCDlg::OnBnClickedBtnOpen()
{
	CFileDialog dlg(
		TRUE,
		_T("bmp"),
		nullptr,
		OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST,
		_T("图像文件 (*.bmp;*.jpg;*.png)|*.bmp;*.jpg;*.png|所有文件 (*.*)|*.*||"),
		this
	);

	if (dlg.DoModal() != IDOK)
	{
		return;
	}

	m_imagePath = dlg.GetPathName();

	CT2A pathA(m_imagePath);
	std::string imagePath(pathA);

	m_originalImage = cv::imread(imagePath);

	if (m_originalImage.empty())
	{
		AfxMessageBox(_T("图像读取失败，请检查图片路径。"));
		return;
	}

	m_resultImage.release();

	ShowMatOnPicture(m_originalImage, IDC_PIC_ORIGINAL);

	SetDlgItemText(IDC_TEXT_TYPE, _T("类别："));
	SetDlgItemText(IDC_TEXT_SCORE, _T("置信度："));
	SetDlgItemText(IDC_TEXT_COUNT, _T("瑕疵数量："));
	SetDlgItemText(IDC_TEXT_MESSAGE, _T("说明：图片已导入，请点击开始检测"));
}



void CDefectMFCDlg::OnBnClickedBtnDetect()
{
	if (m_imagePath.IsEmpty() || m_originalImage.empty())
	{
		AfxMessageBox(_T("请先打开一张图片。"));
		return;
	}

	CT2A pathA(m_imagePath);
	std::string imagePath(pathA);

	DetectionResult result = m_engine.detectImage(imagePath);

	if (result.typeId == "error")
	{
		AfxMessageBox(StringToCString(result.message));
		return;
	}

	m_resultImage = result.resultImage.clone();

	ShowMatOnPicture(m_resultImage, IDC_PIC_RESULT);

	CString typeText = _T("类别：") +
		StringToCString(result.typeId) +
		_T(" ") +
		StringToCString(result.typeName);

	CString scoreText;
	scoreText.Format(
		_T("置信度：%.3f"),
		result.score
	);

	CString countText;
	countText.Format(
		_T("瑕疵数量：%d"),
		static_cast<int>(result.boxes.size())
	);

	CString messageText = _T("说明：") + StringToCString(result.message);

	SetDlgItemText(IDC_TEXT_TYPE, typeText);
	SetDlgItemText(IDC_TEXT_SCORE, scoreText);
	SetDlgItemText(IDC_TEXT_COUNT, countText);
	SetDlgItemText(IDC_TEXT_MESSAGE, messageText);
}

void CDefectMFCDlg::ShowMatOnPicture(const cv::Mat& image, UINT pictureId)
{
	if (image.empty())
	{
		return;
	}

	CStatic* pPicture = (CStatic*)GetDlgItem(pictureId);

	if (pPicture == nullptr)
	{
		return;
	}

	CRect rect;
	pPicture->GetClientRect(&rect);

	int targetW = rect.Width();
	int targetH = rect.Height();

	if (targetW <= 0 || targetH <= 0)
	{
		return;
	}

	cv::Mat displayImage;

	double scaleX = static_cast<double>(targetW) / image.cols;
	double scaleY = static_cast<double>(targetH) / image.rows;
	double scale = std::min(scaleX, scaleY);

	int newW = static_cast<int>(image.cols * scale);
	int newH = static_cast<int>(image.rows * scale);

	cv::resize(image, displayImage, cv::Size(newW, newH));

	cv::Mat bgrImage;

	if (displayImage.channels() == 1)
	{
		cv::cvtColor(displayImage, bgrImage, cv::COLOR_GRAY2BGR);
	}
	else
	{
		bgrImage = displayImage;
	}


	CImage cimage;
	cimage.Create(bgrImage.cols, bgrImage.rows, 24);

	for (int y = 0; y < bgrImage.rows; ++y)
	{
		uchar* srcRow = bgrImage.ptr<uchar>(y);
		uchar* dstRow = (uchar*)cimage.GetPixelAddress(0, y);

		memcpy(dstRow, srcRow, bgrImage.cols * 3);
	}

	CDC* pDC = pPicture->GetDC();

	if (pDC != nullptr)
	{
		pDC->FillSolidRect(rect, RGB(240, 240, 240));

		int offsetX = (targetW - bgrImage.cols) / 2;
		int offsetY = (targetH - bgrImage.rows) / 2;

		cimage.Draw(
			pDC->m_hDC,
			offsetX,
			offsetY,
			bgrImage.cols,
			bgrImage.rows
		);

		pPicture->ReleaseDC(pDC);
	}
}


