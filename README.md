# 💊 Drug-Target Interaction Predictor

Machine learning models to predict binding between drug molecules and protein targets using molecular fingerprints and sequence features.

![Model Results](figures/model_results.png)

## 🎯 Project Overview

This project uses machine learning to predict whether a drug molecule will bind to a protein target - a critical step in drug discovery.

## 📊 Results

| Model | CV AUC | Test Accuracy | Test AUC |
|-------|--------|---------------|----------|
| **Random Forest** | **0.900** | **93.5%** | **0.899** |
| Gradient Boosting | 0.899 | ~93% | ~0.89 |
| Logistic Regression | 0.808 | ~88% | ~0.81 |

## 🧬 Dataset

- **Source**: Davis Kinase Binding Dataset
- **Drugs**: 68 kinase inhibitors
- **Targets**: 442 kinase proteins
- **Interactions**: 30,056 drug-target pairs
- **Features**: 2,079 (molecular fingerprints + protein composition)

## 🚀 Quick Start

```bash
git clone https://github.com/Ch-garima/drug-target-interaction.git
cd drug-target-interaction
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python src/download_data.py
python src/create_features.py
python src/train_models.py
