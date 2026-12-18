# MeowCare AI — Limitations and Responsible Use

## 1. Simulated Data

本專案使用三隻模擬貓咪及 483 筆模擬飲水事件，
用於展示資料分析及智慧代理能力。

資料並非來自真實家庭、動物醫院或即時攝影設備，
因此不得用於推論真實貓咪的健康狀況。

## 2. Drinking Duration vs. Water Volume

系統目前僅記錄飲水事件次數及飲水時長。

由於缺乏實際流量或重量感測資料，
無法將飲水秒數直接換算為毫升數。

## 3. Monitoring Assumption

模擬資料採用完整監測假設。

零筆飲水事件代表模擬期間內沒有觀察到事件，
不代表真實貓咪完全沒有飲水。

模擬期間之外的資料應視為不可用。

## 4. Knowledge Base Limitations

知識庫目前包含 21 份文件及 21 個知識片段。

部分內容透過 AI 輔助整理，
尚未完成所有來源的人工事實查核及授權確認。

公開發布前應檢查來源正確性、使用條款與再散布權利。

## 5. LLM and Retrieval Limitations

LLM 仍可能產生錯誤、不完整或不符合證據的回答。

進階檢索、引用機制及品質驗證可協助降低部分風險，
但不能完全消除幻覺或語意錯誤。

引用格式正確不代表所有回答內容均已受到證據支持。

## 6. Clinical Safety

本系統不提供臨床診斷、處方或治療決策。

若貓咪出現異常症狀，
應由合格獸醫進行專業評估。

規則式安全檢查不能涵蓋所有醫療風險。

## 7. External Service Dependency

系統依賴 Groq API、模型下載服務及 Colab 運算資源。

可能受到以下因素影響：

- API Rate Limits
- API Authentication Failure
- Network Interruption
- Model Availability
- GPU Resource Availability
- Temporary Gradio Share Link

開發期間曾發生 API 額度限制與憑證失效事件。

受外部服務異常影響的實驗紀錄應完整保留，
並與正常服務條件下的功能評估分開分析。

## 8. Evaluation Limitations

目前已完成多階段離線測試及開發環境中的介面操作驗證。

正式 End-to-End 評估仍待完成。

測試資料規模有限，且部分測試案例源自開發階段，
因此結果不能直接推廣至所有真實使用情境。

人工語意驗證與大規模使用者研究尚未完成。

## 9. Deployment Limitations

GitHub 封裝及獨立 Colab Demo 尚待完成與驗證。

目前不應將開發環境中的成功執行，
視為已完成跨環境部署驗證。

## 10. Responsible Use

本專案定位為生成式 AI 課程的學術展示作品。

未經進一步資料驗證、安全評估及專業審查，
不建議直接部署為正式商業或醫療照護服務。
