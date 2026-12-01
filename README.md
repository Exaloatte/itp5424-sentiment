# ITP4524 Section B：E-Commerce Sentiment Analysis

本專案為 ITP4524 Artificial Intelligence and Machine Learning 的小組作業（Section B）。我們使用 Women's E-Commerce Clothing Reviews dataset，建立並比較 Classical Machine Learning 模型（TF-IDF + LogReg、LinearSVC、MultinomialNB）與 Deep Learning 模型（DistilBERT）在正負面情緒分類上的表現。

## 快速導覽

* [專案階段與進度](#專案階段與進度)

* [共用參考文獻 (Shared References)](#共用參考文獻-shared-references)

* [組員分工總覽](#組員分工總覽)

* [Member A](#member-a)

* [Member B](#member-b)

* [Member C](#member-c)

* [Member D](#member-d)

* [Extra Task (Optional): Streamlit Demo](#extra-task-optional-streamlit-demo)

* [Moodle 最終繳交清單](#moodle-最終繳交清單)

## 專案階段與進度

目前狀態：Phase 0 與 Phase 2（Data Audit、Data Cleaning、Binary Labeling、80/20 Split 及 EDA 圖表）已經完成並上載至 GitHub。Member B 與 Member C 現可立即開始執行各自階段的任務。

| Phase | 內容摘要 | 負責組員 | 目前進度 | 
| ----- | ----- | ----- | ----- | 
| Phase 0: Setup | 建立 GitHub Repository、資料夾結構與 `.gitignore` | Member A | 已完成 | 
| Phase 1: Problem Analysis | 撰寫報告 Problem Analysis 章節 | Member A | 進行中 | 
| Phase 2: Data Prep & EDA | Data Audit、Data Cleaning、Binary Labeling、80/20 Split、產出 5 張 EDA Figures | Member A | 程式與圖表已完成 | 
| Phase 3: Solution Design | 繪製 Pipeline Architecture Diagram、撰寫模型與 Metrics 選擇理由 | Member B | 可立即開始 | 
| Phase 4: Classical ML Models | 於 Google Colab 訓練 LogReg、LinearSVC、MultinomialNB 並匯出 Metrics | Member B | 可立即開始 | 
| Phase 5: Transformer Model | 於 Google Colab (T4 GPU) 微調 DistilBERT 並匯出 Metrics | Member C | 可立即開始 | 
| Phase 6: Evaluation & Error Analysis | 整合 4 模型對比表、繪製 Confusion Matrix 與 ROC Curve、進行 20 條 Error Analysis | Member D | 待 Member B、C 上載結果 | 
| Phase 7: Report Integration | 整合所有報告章節、檢查格式與引用、匯出最終 PDF | 全體 | 待上述完成 | 
| Extra Task (Optional) | 建立並執行本地 Streamlit Live Demo | 選做 | 選做項目 | 

## 共用參考文獻 (Shared References)

本專題使用的數據集與主要套件已固定。各位組員在撰寫各自負責的 Report 章節時，請依各自章節指定的 APA 內文引用格式 (In-text Citation) 使用:

1. **Kaggle Dataset** — In-text citation: `(Agarwal, 2018)`

   * Agarwal, N. (`nicapotato`). (2018). *Women's E-Commerce Clothing Reviews* \[Data set\]. Kaggle. https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

2. **Scikit-learn Library** — In-text citation: `(Pedregosa et al., 2011)`

   * Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*, 2825–2830.

3. **DistilBERT Paper** — In-text citation: `(Sanh et al., 2019)`

   * Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter. *arXiv preprint arXiv:1910.01108*. https://arxiv.org/abs/1910.01108

4. **Hugging Face Transformers Library** — In-text citation: `(Wolf et al., 2020)`

   * Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., ... Rush, A. M. (2020). Transformers: State-of-the-art natural language processing. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, 38–45. https://doi.org/10.18653/v1/2020.emnlp-demos.6

## 組員分工總覽

Member A 已由建立 Repo 的組員負責。

| 角色 | 負責技術任務 | 負責報告章節 (English) | 執行環境 | 
| ----- | ----- | ----- | ----- | 
| [Member A](#member-a) | Phase 2: Data Cleaning 與 EDA | Cover Page, Problem Analysis, Dataset Preparation & Analysis | Google Colab（已完成） | 
| [Member B](#member-b) | Phase 3: Pipeline Diagram, Phase 4: Classical ML Models | Solution Design, Solution Implementation (Classical ML) | Google Colab | 
| [Member C](#member-c) | Phase 5: DistilBERT Fine-Tuning | Solution Implementation (Transformer) | Google Colab (T4 GPU) | 
| [Member D](#member-d) | Phase 6: Model Evaluation 與 Error Analysis | Abstract, Findings & Evaluation | Google Colab | 

## 專案資料夾結構

```
itp5424-sentiment/
├── data/
│   ├── train.csv                  # 共用訓練集 (15,848 筆，已上載)
│   └── test.csv                   # 共用測試集 (3,963 筆，已上載)
├── figures/                       # 報告用的 PNG 圖表（EDA 圖表已上載）
├── models/
│   ├── LogReg.pkl                 # (Member B 產出)
│   ├── LinearSVC.pkl              # (Member B 產出)
│   └── MultinomialNB.pkl          # (Member B 產出)
├── notebooks/                     # Google Colab .ipynb 檔案
├── results/
│   ├── classical_metrics.csv      # (Member B 產出)
│   ├── classical_predictions.csv  # (Member B 產出)
│   ├── distilbert_metrics.csv     # (Member C 產出)
│   ├── distilbert_predictions.csv # (Member C 產出)
│   ├── model_comparison.csv       # (Member D 產出)
│   └── error_analysis_20.csv      # (Member D 產出)
├── src/
│   ├── train_classical.py         # Member B 執行的 Classical ML 訓練腳本
│   ├── train_distilbert.py        # Member C 執行的 DistilBERT 訓練腳本
│   └── evaluate.py                # Member D 執行的模型評估與圖表腳本
├── demo/
│   └── app.py                     # (Extra Task 選做)
└── README.md

```

## 各組員詳細執行步驟

### Member A

**已完成項目：**

* \[x\] 建立 GitHub Repository、資料夾結構與 `.gitignore`。

* \[x\] 完成 Raw Dataset (23,486 筆) 的 Data Audit 與 Data Cleaning（移除 845 筆缺失 `Review Text`、7 筆重複評論、2,823 筆 `Rating == 3` 中立評論，剩餘 19,811 筆；正負比例為 88.04% Positive / 11.96% Negative）。

* \[x\] 完成 Stratified 80/20 Split，產出並上載 `data/train.csv` (15,848 筆)、`data/test.csv` (3,963 筆)、`figures/` 內 5 張 EDA Figures 以及 Phase 2 Notebook。

**撰寫報告章節（Report Writing — Write in English）：**

* \[ \] 開啟小組 Word 報告並撰寫以下章節：

  * **Cover Page:** Write the project title, all 4 members' names, student IDs, and state that everyone contributed **25%** equally.

  * **Problem Analysis (1–2 paragraphs):**

    * **What is the problem?** Teaching an AI to read clothing reviews and decide if the customer is happy (Positive) or unhappy (Negative).

    * **Why does it matter?** Online shops get thousands of reviews and cannot read them all manually. AI helps spot bad products or sizing issues quickly.

    * **Our 4 Goals:** (1) Clean the review data, (2) Build 3 fast basic models and 1 advanced AI model (DistilBERT), (3) Compare their accuracy and speed, and (4) Recommend the best model for a real company.

  * **Dataset Preparation & Analysis:**

    * **Citation to use:** Cite `(Agarwal, 2018)` once when introducing the Kaggle dataset.

    * **Data Cleaning Table:** Show how we started with **23,486** raw reviews from Kaggle and removed blank reviews (845), duplicates (7), and neutral 3-star reviews (2,823), leaving **19,811** clean reviews (split 80% for training, 20% for testing).

    * **Text Cleaning:** Explain that we combined `Title` + `Review Text`, kept negation words (like *"not"*, *"never"*), and turned 4–5 stars into `1` (Positive) and 1–2 stars into `0` (Negative).

    * **Insert & Explain the 5 Charts (`figures/01` to `05`):** Put the 5 EDA images into the report and write 2–3 sentences under each explaining what it shows (especially that **88% of reviews are Positive** and only **12% are Negative**, and that negative reviews often complain about sizing like *"runs small"*).

### Member B

**目標：** 繪製 Pipeline Architecture Diagram，並於 Google Colab 執行 `src/train_classical.py` 訓練 3 個 Classical ML 模型（Logistic Regression、LinearSVC、MultinomialNB），匯出模型檔案與 Metrics。

#### 步驟 1：繪製系統架構圖（Phase 3）

* \[ \] 使用畫圖工具（如 draw.io、Canva 或 PowerPoint）繪製一張系統架構圖（Pipeline Diagram）：

  * `Raw Reviews (CSV)` -> `Data Cleaning & Stratified 80/20 Split` -> 分為兩條路線：

    * 上路：`clean_text` -> `TF-IDF (1-2 grams)` -> `LogReg / LinearSVC / MultinomialNB`

    * 下路：`raw_text` -> `DistilBERT Tokenizer` -> `Fine-tuned DistilBERT`

  * 兩路匯合至 `Evaluation (Accuracy, Macro-F1, ROC-AUC, Confusion Matrix, Error Analysis)`。

* \[ \] 將圖片匯出並儲存為 `figures/00_pipeline_architecture.png`。

#### 步驟 2：於 Google Colab 訓練 Classical ML 模型（Phase 4）

1. \[ \] 開啟 Google Colab 並建立新 Notebook。

2. \[ \] 在 Cell 1 執行以下指令下載專案資料與腳本：

   ```
   !git clone https://github.com/Exaloatte/itp5424-sentiment.git
   %cd itp5424-sentiment
   
   ```

3. \[ \] 在 Cell 2 執行位於 Repo 內的 `src/train_classical.py` 腳本（約 10 秒內完成，並輸出 3 個模型的 Accuracy、Macro-F1、ROC-AUC 及 Confusion Matrix）：

   ```
   !python src/train_classical.py
   
   ```

4. \[ \] 在 Cell 3 打包並立即下載所有輸出檔案（避免 Colab 斷線後檔案遺失）：

   ```
   !zip -r memberB_outputs.zip models/LogReg.pkl models/LinearSVC.pkl models/MultinomialNB.pkl results/classical_metrics.csv results/classical_predictions.csv
   from google.colab import files
   files.download("memberB_outputs.zip")
   
   ```

5. \[ \] 於 Colab 點選 `File` -> `Download` -> `Download .ipynb`，將檔案命名為 `train_classical.ipynb`。

#### 步驟 3：上載成果至 GitHub

* \[ \] 解壓縮 `memberB_outputs.zip`，將所有檔案放入本機 Repo 對應路徑（`models/LogReg.pkl`、`models/LinearSVC.pkl`、`models/MultinomialNB.pkl`、`results/classical_metrics.csv`、`results/classical_predictions.csv`、`notebooks/train_classical.ipynb`、`figures/00_pipeline_architecture.png`），並於 Terminal 執行以下 Git 指令推送至 GitHub（若未使用本機 Git，亦可於 GitHub 網頁對應資料夾點選 `Add file` -> `Upload files` 逐一上載）：

  ```
  git pull origin main
  git add models/LogReg.pkl models/LinearSVC.pkl models/MultinomialNB.pkl results/classical_metrics.csv results/classical_predictions.csv notebooks/train_classical.ipynb figures/00_pipeline_architecture.png
  git commit -m "Add pipeline diagram, classical ML models, and metrics"
  git push origin main
  
  ```

* \[ \] 完成後在群組通知組員，如：“Member B 已完成”。

#### 步驟 4：撰寫報告章節（Report Writing — Write in English）

* \[ \] 開啟小組 Word 報告並撰寫以下兩個章節：

  * **Citation to use:** Cite `(Pedregosa et al., 2011)` once when introducing `scikit-learn` and the classical models.

  * **Solution Design:**

    * **Flowchart:** Embed the system diagram (`figures/00_pipeline_architecture.png`) showing: `Raw CSV` -> `Clean & Split` -> `4 Models (3 Classical + DistilBERT)` -> `Compare Results`.

    * **Why these models?** Explain that we test 3 fast, simple models (**Logistic Regression, LinearSVC, Multinomial Naive Bayes**) as our baseline, and compare them against a smart, modern deep learning model (**DistilBERT**) to see if the extra computing power is worth it.

    * **Why Macro-F1?** Because 88% of reviews are positive, a lazy model that guesses "Positive" every time would still get 88% Accuracy. Therefore, we use **Macro-F1** and **Negative Recall** to make sure the models actually catch unhappy reviews.

  * **Solution Implementation (Classical ML):**

    * List the Python tools used (`pandas`, `scikit-learn`, `TfidfVectorizer`).

    * Explain how text was turned into numbers using **TF-IDF** with 1-word and 2-word phrases (`ngram_range=(1,2)`, `max_features=50000`).

    * State that we used `class_weight="balanced"` (so the models pay extra attention to the rare 12% negative reviews) and `random_state=42`.

### Member C

**目標：** 於 Google Colab (T4 GPU) 執行 `src/train_distilbert.py` 微調 `distilbert-base-uncased` 模型，並匯出 Metrics 與預測結果。

#### 步驟 1：設定 Colab GPU 環境

1. \[ \] 開啟 Google Colab 並建立新 Notebook。

2. \[ \] 點選上方選單 `Runtime` -> `Change runtime type` -> 選擇 **T4 GPU** -> 儲存。（未啟用 GPU 將導致訓練時間大幅延長。）

#### 步驟 2：執行 DistilBERT Fine-Tuning（Phase 5）

1. \[ \] 在 Cell 1 安裝必要套件並下載專案（內含訓練腳本 `src/train_distilbert.py`）：

   ```
   !pip install -q transformers datasets accelerate scikit-learn
   !git clone https://github.com/Exaloatte/itp5424-sentiment.git
   %cd itp5424-sentiment
   
   ```

2. \[ \] 在 Cell 2 執行位於 Repo 內的 `src/train_distilbert.py` 腳本（該腳本會自動讀取 `data/train.csv` 與 `data/test.csv` 的 `raw_text` 欄位，並以 `max_length=128`、`batch_size=16`、`learning_rate=2e-5`、`2 epochs`、`seed=42` 進行微調）。確認輸出第一行顯示 `Using device: CUDA GPU`，並記錄訓練耗時與各項 Metrics：

   ```
   !python src/train_distilbert.py
   
   ```

3. \[ \] 在 Cell 3 立即打包並下載所有輸出檔案：

   ```
   !zip -r distilbert_model.zip models/distilbert/
   from google.colab import files
   files.download("results/distilbert_metrics.csv")
   files.download("results/distilbert_predictions.csv")
   files.download("distilbert_model.zip")
   
   ```

4. \[ \] 於 Colab 點選 `File` -> `Download` -> `Download .ipynb`，將檔案命名為 `train_distilbert.ipynb`。

#### 步驟 3：上載成果至 GitHub

* \[ \] 將小型輸出檔案放入本機 Repo 對應路徑（`results/distilbert_metrics.csv`、`results/distilbert_predictions.csv`、`notebooks/train_distilbert.ipynb`），並於 Terminal 執行以下 Git 指令推送至 GitHub（若未使用本機 Git，亦可於 GitHub 網頁對應資料夾點選 `Add file` -> `Upload files` 逐一上載）：

  ```
  git pull origin main
  git add results/distilbert_metrics.csv results/distilbert_predictions.csv notebooks/train_distilbert.ipynb
  git commit -m "Add DistilBERT evaluation metrics, predictions, and notebook"
  git push origin main
  
  ```

* \[ \] 注意：切勿將 `distilbert_model.zip` 或 `models/distilbert/` 加入 `git add` 或上載至 GitHub（檔案超過 100 MB 上限會導致 `git push` 失敗）。請將 `distilbert_model.zip` 保留於個人電腦或 Google Drive，供最後繳交 Moodle 使用。

* \[ \] 完成後在群組通知組員，如：“Member C 已完成”。

#### 步驟 4：撰寫報告章節（Report Writing — Write in English）

* \[ \] 開啟小組 Word 報告並撰寫以下章節：

  * **Solution Implementation (Transformer):**

    * **Citations to use:** Cite `(Sanh et al., 2019)` once when introducing DistilBERT, and `(Wolf et al., 2020)` once when mentioning the Hugging Face `transformers` library.

    * **What is DistilBERT?** Explain in 2 sentences that it is a pre-trained Transformer AI model that reads whole sentences in context (so it understands tricky phrases like *"I wanted to love this, but..."*).

    * **Training Settings:** Write down the exact settings used in Google Colab:

      * Hardware: NVIDIA T4 GPU

      * Model: `distilbert-base-uncased`

      * Settings: `max_length=128`, `batch_size=16`, `learning_rate=2e-5`, `2 epochs`, `seed=42`

    * **Training Time:** State how many seconds/minutes it took to finish training (from `distilbert_metrics.csv`).

### Member D

**目標：** 待 Member B 與 Member C 上載 `results/` 內的檔案後，於 Google Colab 執行 `src/evaluate.py` 整合 4 個模型的表現數據、繪製評估圖表，並進行 Error Analysis。

#### 步驟 1：於 Google Colab 執行評估腳本（Phase 6）

1. \[ \] 開啟 Google Colab 建立新 Notebook，在 Cell 1 下載最新專案（確保已包含 Member B 與 Member C 上載的 `results/*.csv`）：

   ```
   !git clone https://github.com/Exaloatte/itp5424-sentiment.git
   %cd itp5424-sentiment
   
   ```

2. \[ \] 在 Cell 2 執行位於 Repo 內的 `src/evaluate.py` 腳本，自動產出以下檔案：

   * `results/model_comparison.csv`：4 個模型的完整 Metrics 對比表（Accuracy、Macro-F1、正負類 Precision/Recall、ROC-AUC、訓練時間）。

   * `figures/06_confusion_matrices.png`：最佳 Classical ML 模型與 DistilBERT 的 Confusion Matrix 對比圖。

   * `figures/07_roc_curves.png`：4 個模型的 ROC Curve 對比圖。

   * `results/error_analysis_20.csv`：20 條模型預測錯誤的測試集評論清單。

   ```
   !python src/evaluate.py
   
   ```

3. \[ \] 在 Cell 3 打包下載上述檔案，並於 Colab 點選 `File` -> `Download` -> `Download .ipynb`，將 Notebook 命名為 `evaluate_models.ipynb`：

   ```
   !zip -r memberD_outputs.zip results/model_comparison.csv results/error_analysis_20.csv figures/06_confusion_matrices.png figures/07_roc_curves.png
   from google.colab import files
   files.download("memberD_outputs.zip")
   
   ```

#### 步驟 2：進行 Error Analysis 與上載成果

* \[ \] 開啟 `results/error_analysis_20.csv`，人工檢視這 20 條預測錯誤的評論並歸納錯誤類型（例如：否定詞反轉、混合情緒、反諷、評論過短、星級評分與文字內容不符），挑選 5 條具代表性的案例整理成表格放入報告。

* \[ \] 將所有檔案放入本機 Repo 對應路徑（`results/model_comparison.csv`、`results/error_analysis_20.csv`、`figures/06_confusion_matrices.png`、`figures/07_roc_curves.png`、`notebooks/evaluate_models.ipynb`），並於 Terminal 執行以下 Git 指令推送至 GitHub（若未使用本機 Git，亦可於 GitHub 網頁對應資料夾點選 `Add file` -> `Upload files` 逐一上載）：

  ```
  git pull origin main
  git add results/model_comparison.csv results/error_analysis_20.csv figures/06_confusion_matrices.png figures/07_roc_curves.png notebooks/evaluate_models.ipynb
  git commit -m "Add model comparison table, evaluation plots, and error analysis"
  git push origin main
  
  ```

* \[ \] 完成後可在群組通知組員，如：“Member D 已完成”。

#### 步驟 3：撰寫報告章節（Report Writing — Write in English）

* \[ \] 開啟小組 Word 報告並撰寫以下兩個章節：

  * **Findings & Evaluation:**

    * **Comparison Table:** Copy all numbers from `results/model_comparison.csv` into a neat table comparing all 4 models (Accuracy, Macro-F1, Negative Precision/Recall, ROC-AUC, and Training Time).

    * **Insert Charts:** Put `figures/06_confusion_matrices.png` and `figures/07_roc_curves.png` into the report and describe which model made the fewest mistakes on negative reviews.

    * **Error Analysis (5 Examples):** Open `results/error_analysis_20.csv`, pick **5 interesting reviews** where the AI guessed wrong, put them in a small table, and explain *why* the AI failed (e.g., sarcasm, mixed feelings like *"great color but terrible fit"*, or the customer gave 1 star by mistake even though the text sounds happy).

    * **Final Recommendation:** Answer this question clearly: *Which model should a real company use?* (For example: DistilBERT is slightly more accurate, but Logistic Regression is 100 times faster and runs on a cheap CPU—explain which one is better depending on the company's budget).

  * **Abstract (Write this LAST, 150–250 words):**

    * Write one short paragraph (strictly 150 to 250 words, no tables, no citations) covering 5 sentences:

      1. **Problem:** Classifying e-commerce clothing reviews as positive or negative.

      2. **Dataset:** 19,811 cleaned reviews from Kaggle (88% positive, 12% negative).

      3. **Methods:** Compared 3 TF-IDF models against fine-tuned DistilBERT.

      4. **Key Results:** State which model got the highest Macro-F1 and ROC-AUC (with exact numbers).

      5. **Conclusion:** One sentence on which model is best for real-world deployment.

## Extra Task (Optional): Streamlit Demo

此項目為選做加分項，不屬於任何單一組員的必做任務。如時間充裕，任何組員皆可於本機電腦（VS Code / Terminal）執行即時預測網頁作為展示用途。

1. \[ \] 待 Member B 上載 `models/LogReg.pkl` 後，於本機 Terminal 執行：

   ```
   git clone https://github.com/Exaloatte/itp5424-sentiment.git
   cd itp5424-sentiment
   pip install streamlit joblib scikit-learn
   streamlit run demo/app.py
   
   ```

2. \[ \] 瀏覽器自動開啟後，輸入正面與負面測試評論（如包含 `"not true to size"` 或 `"wanted to love this, but..."`）測試即時分類結果，並可截圖存為 `figures/08_streamlit_demo.png`。

## Moodle 最終繳交清單

提交至 Moodle 前，請全體組員核對以下項目：

* \[ \] **Project Report (PDF)：** 包含 Cover Page（專案名稱、組員姓名、學號及平均貢獻度）、Abstract (150–250 字)、完整正文各章節及共用參考文獻 (References)。

* \[ \] **Source Code：** 所有 `src/` 腳本與 `notebooks/` 檔案（如有完成選做項目則連同 `demo/app.py`）。

* \[ \] **Datasets：** `data/train.csv` 與 `data/test.csv`。

* \[ \] **Models：** `models/*.pkl` 及 Member C 備份之 DistilBERT 模型檔案（視 Moodle 檔案大小上限調整）。