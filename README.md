# Placement Data Insights

**Placement Data Insights** is a complete interactive Python & Streamlit analytics dashboard built for college placement cells, coordinators, and students. It transforms raw CSV placement records into clear KPI metrics, branch-wise and company-wise breakdowns, CGPA vs. package trends, and Scikit-learn regression-based package estimates.

---

## Key Features

1. **CSV Upload & Data Validation**
   - Supports CSV files with `Branch`, `CGPA`, `Company`, and `Package` columns (case-insensitive matching).
   - Validates data types and numeric bounds (`0.0 <= CGPA <= 10.0`, `Package >= 0`).
   - Handles missing values (either drops incomplete rows or imputes median numeric values when enabled) and removes exact duplicate records.
   - Displays a Data Quality Summary and interactive table viewer.

2. **Interactive Executive Dashboard**
   - Glass-style KPI cards for **Total Students**, **Total Placement Offers**, **Total Companies**, **Average Package**, **Highest Package**, and **Number of Branches**.
   - Global **Minimum CGPA** sidebar slider that dynamically updates all KPIs, tables, and charts.

3. **Branch-wise Analysis**
   - Compares average, median, and highest packages, offer counts, placement rates, and average CGPA across branches.
   - Interactive Plotly bar and grouped comparison charts + downloadable branch summary CSV.

4. **Company-wise Analysis**
   - Counts offers per recruiting company, ranks top hiring partners, and visualizes offer volumes and compensation benchmarks.
   - Includes company search and individual offer inspection.

5. **CGPA Analysis**
   - Interactive Plotly scatter plot showing CGPA vs. Package colored by branch with hover tooltips and optional linear trendline.
   - CGPA bracket performance table (`Below 7.0`, `7.0 – 7.99`, `8.0 – 8.99`, `9.0 – 10.0`) and Pearson correlation.

6. **Machine Learning – Package Prediction**
   - Trains a **Scikit-learn `LinearRegression`** model using CGPA to predict Package (LPA) with configurable train/test splits.
   - Displays **MAE (Mean Absolute Error)**, **R² Score**, Actual vs. Predicted scatter chart, Regression Fit chart, and a test-set comparison table.
   - Interactive CGPA input to estimate packages, with clear validation and a prominent notice that predictions are statistical estimates—not guaranteed offers.

---

## Technology Stack

- **Python**
- **Streamlit** (100% of the web UI, styled with custom Navy Blue & White CSS)
- **Pandas & NumPy** (data cleaning, aggregation, trendlines)
- **Plotly** (interactive visualizations)
- **Matplotlib** (included in supported stack)
- **Scikit-learn** (Linear Regression, train/test split, MAE, R²)

---

## Project Structure

```text
Placement_Data_Insights/
├── app.py
├── data/
│   └── sample_placement.csv
├── modules/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── analysis.py
│   ├── prediction.py
│   └── visualizations.py
├── requirements.txt
└── README.md
```

> **Note:** `data/sample_placement.csv` contains clearly labelled demonstration records (e.g., `DemoTech Systems`, `SampleSoft Labs`, `MockCloud Corp`) for testing and exploration, not real college placement statistics.

---

## Installation Instructions

1. **Open a terminal** in the `Placement_Data_Insights` project folder:
   ```bash
   cd Placement_Data_Insights
   ```

2. **Create and activate a Python virtual environment** (recommended):
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
   The dashboard will open automatically in your default browser (usually at `http://localhost:8501`).

---

## Running in VS Code (Step-by-Step)

1. Open **VS Code** and select **File → Open Folder...** → choose `Placement_Data_Insights`.
2. Install the official **Python** extension by Microsoft if not already installed.
3. Open the VS Code integrated terminal (`Ctrl + ~` or **Terminal → New Terminal**).
4. Create and select your virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
5. Press `Ctrl + Shift + P`, search for **Python: Select Interpreter**, and pick the `.venv` interpreter.
6. Start the app from the VS Code terminal:
   ```powershell
   streamlit run app.py
   ```
7. Hold `Ctrl` and click the `http://localhost:8501` URL printed in the terminal to view the app in your browser.
