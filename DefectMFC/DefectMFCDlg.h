
// DefectMFCDlg.h: 头文件
//

#pragma once
#include <opencv2/opencv.hpp>
#include "DefectEngine.h"


// CDefectMFCDlg 对话框
class CDefectMFCDlg : public CDialogEx
{
// 构造
public:
	CDefectMFCDlg(CWnd* pParent = nullptr);	// 标准构造函数

// 对话框数据
#ifdef AFX_DESIGN_TIME
	enum { IDD = IDD_DEFECTMFC_DIALOG };
#endif

	protected:
	virtual void DoDataExchange(CDataExchange* pDX);	// DDX/DDV 支持


// 实现
protected:
	HICON m_hIcon;

	// 生成的消息映射函数
	virtual BOOL OnInitDialog();
	afx_msg void OnSysCommand(UINT nID, LPARAM lParam);
	afx_msg void OnPaint();
	afx_msg HCURSOR OnQueryDragIcon();
	DECLARE_MESSAGE_MAP()
public:
	afx_msg void OnBnClickedBtnOpen();
	afx_msg void OnBnClickedBtnDetect();
private:
	CString m_imagePath;
	cv::Mat m_originalImage;
	cv::Mat m_resultImage;
	DefectEngine m_engine;

	void ShowMatOnPicture(const cv::Mat& image, UINT pictureId);

};
