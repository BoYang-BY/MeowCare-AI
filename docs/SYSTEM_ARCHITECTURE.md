# MeowCare AI — System Architecture

## 1. Architecture Overview

MeowCare AI 採用模組化架構，將問題理解、知識檢索、
資料工具、回答生成及品質驗證分離。

以下為概念性系統流程圖，並非 LangGraph 所有節點的逐一映射。

```mermaid
flowchart TD
    U[User Query] --> R[Query Understanding and Router]
    R -->|General Chat| G[General Response]
    R -->|Clarification| C[Clarification Response]
    R -->|Knowledge Query| K[Advanced RAG]
    R -->|Data Analysis| D[Agent Tools]
    R -->|Hybrid Query| H[Tool Planning]
    H --> D
    H --> K
    D --> E[Evidence Collection]
    K --> E
    E --> A[Answer Synthesis]
    A --> V[Quality Validation]
    V --> UI[Gradio Interface]
    G --> UI
    C --> UI
    R -. Service Error .-> X[Error Handling]
    X --> UI
```

## 2. Adaptive Task Routing

| Route | Purpose |
|---|---|
| general_chat | 一般對話與功能介紹 |
| knowledge_query | 貓咪照護知識查詢 |
| data_analysis | 個別貓咪飲水資料分析 |
| hybrid_query | 整合知識與結構化資料 |
| clarification | 資訊不足時進行需求釐清 |

## 3. Advanced RAG Pipeline

1. Query Rewriting：重新整理使用者問題。
2. Multi-query Retrieval：使用原始及重寫問題檢索。
3. Dense Retrieval：透過語意向量與 FAISS 搜尋。
4. Sparse Retrieval：透過 BM25 進行關鍵字搜尋。
5. RRF Fusion：整合不同檢索結果。
6. Cross-encoder Reranking：重新評估文件相關性。
7. Evidence Selection：選擇回答所需的 Top-K 文件。
8. Answer Synthesis：根據證據產生回答及引用。

## 4. Registered Agent Tools

| Tool | Function |
|---|---|
| list_cats | 列出系統中的貓咪 |
| get_cat_profile | 查詢個別貓咪基本資料 |
| get_drinking_records | 查詢飲水事件紀錄 |
| calculate_statistics | 計算飲水統計資訊 |
| compare_periods | 比較不同期間的飲水狀況 |
| generate_trend_chart | 產生飲水趨勢圖 |
| search_knowledge | 檢索貓咪照護知識 |

工具規劃機制負責選擇適當工具、處理參數、
減少重複呼叫及安排執行順序。

## 5. Evidence and Answer Generation

系統將結構化資料與知識文件轉換為可引用的證據，
再由 LLM 整合成自然語言回答。

引用資訊用於追蹤回答依據，
但引用結構正確不等於內容已完成語意事實查核。

## 6. Quality Validation

品質驗證包含：

- 引用結構檢查。
- 結構化數值一致性檢查。
- 時間範圍及資料可用性檢查。
- 飲水量推估限制。
- 部分醫療安全規則。
- 外部服務異常處理。

驗證結果可能為 PASS、WARNING、FAIL 或 SKIPPED。

此機制屬於規則式品質防護，
不能保證所有回答均正確或具有臨床安全性。

## 7. Application Layer

Gradio 介面整合以下功能：

- Chat Interface
- Cat Profile Cards
- Agent Monitor
- Execution Trace
- Evidence and Sources
- Quality Validation Panel
- Interactive Trend Chart

## 8. Core Modules

| Module | Version |
|---|---|
| advanced_rag.py | 2.0.0 |
| agent_tools.py | 1.0.0 |
| adaptive_agent.py | 2.1.1 |
| Quality Validation | 1.1.0 |
| Application Interface | 1.0.0 |

## 9. Deployment Design

預計將核心模組、必要資料、設定及應用程式封裝至 GitHub，
並透過 Google Colab 提供獨立啟動入口。

使用者需自行提供 API 憑證。
核心程式碼不得包含私人 API Key。

目前此部署方式仍待獨立環境驗證。
