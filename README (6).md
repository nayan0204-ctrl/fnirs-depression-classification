# fNIRS Depression Classification using Stroop Task

This project implements a complete end‑to‑end pipeline for classifying
**Healthy vs Depression** subjects using **fNIRS HbO signals** recorded
during a Stroop task.

The workflow follows exactly what was developed step‑by‑step:

------------------------------------------------------------------------

## 📁 Project Structure

    fnirs-depression-classification/
    │
    ├── data/
    │   └── fnirs_data/
    │       ├── StroopTest_Healthy/
    │       └── StroopTest_Depression/
    │
    ├── src/
    │   ├── data_exploration_and_visualization.py
    │   ├── feature_extraction.py
    │   └── classification.py
    │
    ├── results/
    │   ├── dataset_summary.csv
    │   ├── failed_subjects.csv
    │   ├── common_channels.txt
    │   ├── features.csv
    │   ├── block_metrics.csv
    │   └── top_features.csv
    │
    ├── requirements.txt
    └── README.md

------------------------------------------------------------------------

## ✅ Step‑0: Environment Setup

Create virtual environment:

    python -m venv venv
    venv\Scripts\activate

Install dependencies:

    pip install -r requirements.txt

Run scripts always from project root:

    python src\filename.py

------------------------------------------------------------------------

## ✅ Step‑1: Data Exploration & Visualization

File:

    src/data_exploration_and_visualization.py

What this step does:

• Loads every subject\
• Reads NIRX data using MNE\
• Plots RAW intensity signals\
• Applies Optical Density\
• Applies Beer--Lambert Law → HbO\
• Band‑pass filtering (0.01--0.2 Hz)\
• Plots stacked HbO channels\
• Finds COMMON channels across subjects\
• Generates:

    results/dataset_summary.csv
    results/failed_subjects.csv
    results/common_channels.txt

Also visualizes:

• Raw signals\
• HbO after Beer Lambert\
• Stacked channels\
• Common channels

This step validates:

• Subject count\
• Sampling frequency\
• Annotation counts\
• Missing or corrupted subjects

Run:

    python src/data_exploration_and_visualization.py

------------------------------------------------------------------------

## ✅ Step‑2: Feature Extraction

File:

    src/feature_extraction.py

Processing pipeline:

1.  Optical Density\
2.  Beer Lambert Law\
3.  Select HbO only\
4.  Keep COMMON channels (10)\
5.  Band‑pass filtering (0.01--0.2 Hz)\
6.  Epoch extraction using annotations:

```{=html}
<!-- -->
```
    4.0 → Congruent  
    6.0 → Incongruent  
    8.0 → Neutral

Trials are ordered as:

    0–36   → B1 (Congruent)
    36–72  → B2 (Incongruent)
    72–108 → B3 (Neutral)

For each block and channel, 5 features are extracted:

• Mean\
• Peak\
• AUC\
• Slope\
• Std

Total features:

    3 blocks × 10 channels × 5 features = 150 features

Output:

    results/features.csv

Run:

    python src/feature_extraction.py

------------------------------------------------------------------------

## ✅ Step‑3: Classification

File:

    src/classification.py

Models:

• Random Forest\
• XGBoost

Procedure:

• StandardScaler applied\
• 90/10 stratified split\
• Repeated 1000 times\
• Metrics computed:

✓ Accuracy\
✓ Sensitivity\
✓ Specificity

Block combinations tested:

• B1\
• B2\
• B3\
• B1_2\
• B2_3\
• B1_2\_3

Outputs:

    results/block_metrics.csv
    results/top_features.csv

Then:

Top features are extracted using:

• RF importance\
• XGB importance\
• Intersection → common top‑5

Final evaluation is performed using ONLY these top‑5 features.

Run:

    python src/classification.py

------------------------------------------------------------------------

## 📊 Final Outputs

• Full feature table\
• Block‑wise performance\
• Top discriminative HbO features\
• RF + XGB accuracy / sensitivity / specificity\
• Reduced top‑5 feature evaluation

------------------------------------------------------------------------

## 🧠 Key Concepts Used

• fNIRS preprocessing\
• Beer Lambert Law\
• Epoching\
• Block‑wise Stroop design\
• Feature engineering\
• Machine learning\
• Cross‑validation\
• Feature importance

------------------------------------------------------------------------

## 📦 requirements.txt

    mne
    numpy
    pandas
    scikit-learn
    xgboost
    matplotlib
    scipy

------------------------------------------------------------------------

## 🏁 Run Order

    1. data_exploration_and_visualization.py
    2. feature_extraction.py
    3. classification.py

------------------------------------------------------------------------

## ✨ Author

Nayan Suhane

End‑to‑end fNIRS Depression Classification Pipeline.
