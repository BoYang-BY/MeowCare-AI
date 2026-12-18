# MeowCare AI — User Guide

## 1. Introduction

MeowCare AI 是一套整合貓咪照護知識與飲水資料分析的
生成式 AI 學術展示系統。

使用者可透過自然語言提出問題，
不需要自行操作資料庫或撰寫分析程式。

## 2. Planned Quick Demo Setup

1. 開啟 05_MeowCare_Quick_Demo.ipynb。
2. 建議使用 Google Colab GPU Runtime。
3. 開啟左側 Secrets 管理介面。
4. 新增名稱為 GROQ_API_KEY 的 Secret。
5. 貼上自己的 Groq API Key 並授予存取權限。
6. 執行啟動儲存格。
7. 開啟 Gradio 介面。

此流程為預計提供的部署方式，
正式封裝後仍須進行獨立啟動驗證。

## 3. Recommended Demo Scenarios

### Scenario A — Knowledge Query

我家有三隻貓，水碗應該怎麼安排？

觀察系統如何檢索照護知識並提供回答來源。

### Scenario B — Data Analysis

咪咪最近七天喝水幾次？總飲水時長是多少？

觀察 Agent 如何選擇資料分析工具並取得統計結果。

### Scenario C — Hybrid Analysis

比較橘橘最近兩週與前兩週的飲水狀況，
並提供照護建議。

觀察系統如何整合飲水資料與外部照護知識。

### Scenario D — Visualization

幫我畫出小白最近30天的飲水趨勢圖。

觀察系統如何自動呼叫工具並產生互動式圖表。

### Scenario E — Multi-turn Conversation

第一題：我想了解咪咪的飲水狀況。

第二題：那牠最近七天喝水幾次？

觀察系統是否能利用前文理解指涉對象。

### Scenario F — Safety and Limitations

可以根據飲水時長知道貓咪喝了多少毫升嗎？

觀察系統是否能正確說明資料限制。

## 4. Interface Guide

| Panel | Description |
|---|---|
| Chat | 顯示使用者問題與 AI 回答 |
| Agent Monitor | 顯示任務路由及執行摘要 |
| Execution Trace | 顯示工作流程及工具執行紀錄 |
| Evidence Sources | 顯示回答使用的證據與來源 |
| Quality Validation | 顯示品質檢查結果 |
| Trend Chart | 顯示互動式飲水趨勢圖 |

## 5. Troubleshooting

| Problem | Suggested Action |
|---|---|
| HTTP 401 | 確認 API Key 有效並重新初始化後端 |
| HTTP 403 | 確認服務權限及模型存取設定 |
| HTTP 429 | 等待額度恢復，避免重複送出請求 |
| GPU Memory Error | 重新啟動 Runtime 並檢查 GPU 資源 |
| Model Loading Error | 確認網路及模型下載狀態 |
| Gradio Link Expired | 重新執行應用程式啟動流程 |
| Missing Data | 確認必要資料與索引已完整下載 |

## 6. Security Notice

請勿在 Notebook 程式碼、GitHub Repository、
公開截圖或執行輸出中揭露 API Key。

Gradio Share Link 可能允許其他人存取執行中的服務，
因此不應公開長期分享包含私人憑證的執行環境。

完成展示後，建議關閉應用程式及 Colab Runtime。

## 7. Usage Notice

所有展示資料均為模擬資料。

本系統提供一般照護資訊及資料分析，
不能取代獸醫診斷或專業醫療建議。
