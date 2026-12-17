# Optimization of Reinforced Concrete Concentric Square Footing Under Axial Loading Conditions Using Machine Learning Techniques

An end-to-end **IS 456:2000** structural engineering and machine learning web platform built with **Python**, **scikit-learn**, and **Streamlit**. The platform trains, evaluates, and compares **Artificial Neural Network (ANN)**, **Random Forest (RF)**, and **Decision Tree (DT)** models to predict optimized, code-compliant concentric square footing dimensions, concrete/steel quantities, and total construction cost within milliseconds.

---

## 1. Objectives & Scope

- **IS 456:2000 Compliance**: Analyze and design reinforced concrete concentric square footings under axial loading using limit state design checks:
  1. **Soil Bearing Pressure Check** (including 10% footing self-weight allowance)
  2. **One-Way Shear Check** at critical section `d` from the column face (IS 456 Table 19)
  3. **Two-Way (Punching) Shear Check** at critical perimeter `d/2` from the column face (`k_s * 0.25 * sqrt(fck)`)
  4. **Flexural Reinforcement & Development Length (`Ld`)** checks
- **Material & Cost Optimization**: Minimize footing width (`B`), overall depth (`D`), concrete volume (`m³`), steel volume (`m³`) / weight (`kg`), and total cost (`INR`) compared to conventional manual design while remaining **100% IS 456:2000 safe**.
- **Algorithm Comparison**: Train and benchmark **ANN (`MLPRegressor`)**, **Random Forest (`RandomForestRegressor`)**, and **Decision Tree (`DecisionTreeRegressor`)** side-by-side and automatically identify the best-performing model.

---

## 2. Design Parameters & Cost Model

### Fixed Project Parameters
| Parameter | Value |
| :--- | :--- |
| Soil Safe Bearing Capacity (`SBC`) | `200 kN/m²` |
| Concrete Grade | `M25` (`fck = 25 N/mm²`) |
| Steel Grade | `Fe 500` (`fy = 500 N/mm²`) |
| Clear Cover | `30 mm` |

### Variable Input Parameters
| Parameter | Range |
| :--- | :--- |
| Axial Load (`P`) | `500 – 2500 kN` |
| Column Size (`b`) | `230 – 600 mm` |
| Foundation Depth (`Df`) | Automatically computed from load, column size, and SBC (or manually adjustable) |

### Market Unit Cost Rates (INR)
| Item | Configurable Range | Default Rate |
| :--- | :--- | :--- |
| Concrete (`₹/m³`) | `5000 – 6500` | `5750` |
| Reinforcement Steel (`₹/kg`) | `58 – 78` | `68` |
| Earthwork Excavation (`₹/m³`) | `177 – 350` | `265` |
| Formwork / Shuttering (`₹/m²`) | `323 – 700` | `500` |

---

## 3. Machine Learning Performance (1,256 Samples | 1,004 Train / 252 Test)

Dataset: `data/footing_dataset.csv` (1,256 IS 456:2000-verified optimal samples).

| Algorithm | Mean R² | Mean MAPE | Train Time | Inference Time | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (RF)** | **0.99859** | **1.204%** | `0.443 s` | `79.036 ms` | **Best Model** |
| **Artificial Neural Network (ANN)** | **0.99848** | **1.639%** | `0.968 s` | `1.691 ms` | 2nd |
| **Decision Tree (DT)** | **0.99781** | **1.417%** | `0.005 s` | — | 3rd |

### Optimization Proof vs. Conventional Manual Design (1,005-Row Audit)
Evaluated across all 1,005 cases from `Final_Dataset.xlsx` (`data/Manual_vs_ML_Comparison.csv` & `Manual_vs_ML_Optimization_Proof.pdf`):
- **IS 456:2000 Safety Pass Rate (`RF` ML Platform)**: **1,005 / 1,005 (100%)**
- **Mean Concrete Volume Saved** (vs. IS 456-compliant Manual Design): **7.55%**
- **Mean Steel Weight Saved** (vs. IS 456-compliant Manual Design): **5.91%**
- **Mean Total Cost Saved** (vs. IS 456-compliant Manual Design): **6.40%**

---

## 4. Project Structure

```text
D:\DEC-Major Project\
├── app.py                              # Main Streamlit web application (3-algorithm UI + IS 456 tables + charts + PDF export)
├── run_pipeline.py                     # 6-stage visible end-to-end pipeline & automatic browser launcher
├── run_app.bat                         # Single-click Windows launcher (opens visible terminal + runs pipeline + launches app)
├── requirements.txt                    # Python package dependencies
├── .streamlit/
│   └── config.toml                     # Shades-of-blue UI theme configuration
├── src/
│   ├── is456_footing.py                # IS 456:2000 structural analysis, shear/bearing checks, depth & cost formulas
│   ├── optimizer.py                    # Grid/step optimizer & conventional IS 456 manual design baseline
│   ├── dataset_generator.py            # Generates 1,256 IS 456-verified training samples -> data/footing_dataset.csv
│   ├── ml_pipeline.py                  # Trains & evaluates ANN, Random Forest, and Decision Tree -> models/ml_bundle.joblib
│   ├── visualizer.py                   # Footing cross-section/plan CAD-style drawings & ML comparison charts
│   └── report_generator.py             # ReportLab PDF design report generator
├── tests/
│   └── test_footing_design.py          # Pytest unit & integration suite (6 tests)
├── data/
│   ├── footing_dataset.csv             # Generated 1,256-sample IS 456 training dataset
│   ├── model_evaluation_metrics.csv    # Multi-target R², MSE, RMSE, MAE, MAPE metrics table
│   ├── model_evaluation_metrics.json   # Structured evaluation summary
│   ├── pipeline_verification_results.csv # Live prediction vs manual verification table
│   └── Manual_vs_ML_Comparison.csv     # 1,005-row comparison against uploaded Excel dataset
├── models/
│   └── ml_bundle.joblib                # Saved trained ANN, RF, and DT models + test metrics
├── Manual_vs_ML_Optimization_Proof.pdf # PDF proof comparing manual Excel dataset vs ML platform
├── Platform_Backend_Source_Code.pdf    # PDF compilation of all 7 backend & frontend source modules
└── Complete_Project_Technical_Information.pdf # Complete 44-page A-to-Z technical dossier for Phase II report
```

---

## 5. Quick Start (Single-Click Automated Launch)

### Option A: Single-Click Launch (Recommended on Windows)
Double-click **`run_app.bat`** in the project folder.

This opens a visible terminal and automatically runs all 6 stages in sequence:
1. **Environment & Dependency Verification** (`streamlit`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `joblib`, `reportlab`, `pytest`)
2. **Data Preprocessing & Dataset Generation** (`python -u -m src.dataset_generator`)
3. **ML Training & Evaluation** (`python -u -m src.ml_pipeline` -> saves `models/ml_bundle.joblib` & metrics in `data/`)
4. **Live Predictions & IS 456:2000 Verification** (saves `data/pipeline_verification_results.csv`)
5. **Automated Test Suite** (`pytest tests/ -v`)
6. **Automatic Streamlit Launch** on `http://localhost:8502` (stops any stale instance on that port and opens the default browser automatically)

### Option B: Run from Terminal
```powershell
pip install -r requirements.txt
python -u run_pipeline.py
```

### Option C: Launch Web UI Directly (Using Existing Trained Models)
```powershell
python -m streamlit run app.py --server.port 8502
```

---

## 6. Verification & Testing

Run the automated unit and integration test suite at any time:
```powershell
python -m pytest tests/ -v
```
All **6 tests** verify IS 456 Table 19 shear interpolation, optimizer safety & cost savings over manual design across `500–2500 kN`, ML bundle accuracy (`mean R² > 0.99`), and PDF report generation.
