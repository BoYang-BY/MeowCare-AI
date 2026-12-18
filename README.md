# MeowCare AI

### Adaptive Advanced RAG + Intelligent Agent

結合自適應進階 RAG 與智慧代理的貓咪照護系統。

## Project Overview

MeowCare AI 延伸自 MeowCare 貓咪飲水監測與日常管理 APP，
將生成式 AI、進階知識檢索及智慧代理技術整合至貓咪照護情境。

不同於僅能回答一般問題的聊天機器人，本系統能根據使用者的
問題，自動選擇知識檢索、結構化資料分析或混合式任務流程，
並提供具備資料來源、執行紀錄及品質驗證資訊的回答。

## Key Features

- Adaptive Query Understanding：理解問題與任務需求。
- Intelligent Task Routing：自動判斷適合的處理流程。
- Advanced RAG：結合 Dense Retrieval、BM25、RRF 與 Reranking。
- Agent Tool Calling：執行結構化飲水資料查詢與分析。
- Hybrid Analysis：整合照護知識與個別貓咪資料。
- Multi-turn Conversation：支援對話上下文理解。
- Evidence-based Answer：提供回答來源及引用資訊。
- Quality Validation：檢查數值、引用及回答安全性。
- Interactive Dashboard：展示趨勢圖、工具紀錄及品質結果。

## Technology Stack

| Component | Technology |
|---|---|
| Large Language Model | GPT-OSS 120B via Groq |
| Embedding | BAAI/bge-small-zh-v1.5 |
| Dense Retrieval | FAISS |
| Sparse Retrieval | BM25 + Jieba |
| Retrieval Fusion | Reciprocal Rank Fusion |
| Reranking | BAAI/bge-reranker-v2-m3 |
| Agent Workflow | LangGraph |
| Data Processing | Python / Pandas |
| User Interface | Gradio |
| Visualization | Plotly |
| Development | Google Colab |
| Planned Distribution | GitHub |

## Dataset Overview

| Item | Quantity |
|---|---:|
| Knowledge Documents | 21 |
| Knowledge Chunks | 21 |
| Knowledge Categories | 7 |
| Cat Profiles | 3 |
| Drinking Events | 483 |
| Simulation Period | 30 days |

Reference Date: 2026-12-16

所有貓咪基本資料及飲水事件均為模擬資料，
不代表真實動物的健康狀況。

## Quick Start — Planned Release

預計透過 GitHub 與 Google Colab 提供一鍵啟動版本。

1. 開啟 notebooks/05_MeowCare_Quick_Demo.ipynb。
2. 建議選擇 GPU Runtime，例如 T4。
3. 在 Colab Secrets 設定 GROQ_API_KEY。
4. 授予 Notebook 讀取該 Secret 的權限。
5. 執行唯一的啟動 Code Cell。
6. 開啟 Gradio 互動介面。

設計目標為不需要掛載 Google Drive，
也不需要依序執行所有開發 Notebook。

目前獨立部署尚待完成與驗證。

## Example Questions

| Scenario | Example |
|---|---|
| Knowledge Query | 我家有三隻貓，水碗應該怎麼安排？ |
| Data Analysis | 咪咪最近七天喝水幾次？ |
| Hybrid Analysis | 比較橘橘最近兩週與前兩週的飲水狀況，並提供照護建議。 |
| Visualization | 幫我畫出小白最近30天的飲水趨勢圖。 |
| Cat Profiles | 目前系統中有哪些貓咪？ |
| System Limitation | 可以根據飲水時長知道貓咪喝了多少毫升嗎？ |

## Development Notebooks

| Notebook | Purpose |
|---|---|
| 01_Data_Preparation.ipynb | 需求分析、知識庫與模擬資料建立 |
| 02_Advanced_RAG.ipynb | 進階檢索及回答生成 |
| 03_Adaptive_Agent.ipynb | Agent Tools、任務路由與品質驗證 |
| 04_MeowCare_Application.ipynb | Gradio、系統測試及封裝 |
| 05_MeowCare_Quick_Demo.ipynb | 預計提供的一鍵啟動版本 |

## Evaluation Status

核心模組已完成多階段離線驗證，
Gradio 介面亦已進行開發環境中的人工操作測試。

正式 End-to-End 評估仍待完成。
開發期間曾發生 API 額度限制及憑證失效，
相關紀錄將與正常功能測試結果分開保存。

尚未完成的實驗不列為已驗證成果。

## Limitations

- 本專案為生成式 AI 課程之學術展示作品。
- 飲水事件及貓咪基本資料均為模擬資料。
- 飲水時長不可直接換算為實際飲水量。
- 系統不提供臨床診斷或取代獸醫專業判斷。
- 知識文件包含 AI 輔助整理內容，仍需人工來源查核。
- API 額度、模型服務及運算環境可能影響系統可用性。

## Documentation

- [System Architecture](docs/SYSTEM_ARCHITECTURE.md)
- [User Guide](docs/USER_GUIDE.md)
- [Limitations](docs/LIMITATIONS.md)

## Project Information

Version: 1.0.0

Academic Project — Generative AI

MeowCare AI
