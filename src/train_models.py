"""
Train and evaluate drug-target interaction models
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, 
                            roc_auc_score, roc_curve, precision_recall_curve,
                            accuracy_score, f1_score, matthews_corrcoef)
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

def load_data():
    print("📂 Loading feature matrices...")
    X = np.load('data/processed/X_combined.npy')
    y = np.load('data/processed/y.npy')
    print(f"   Features: {X.shape[1]:,}")
    print(f"   Samples: {X.shape[0]:,}")
    return X, y

def train_models(X_train, y_train):
    print("\n🎯 Training models...")
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1, class_weight='balanced'),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    }
    
    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, model in models.items():
        print(f"   Training {name}...")
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
        print(f"      CV AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        model.fit(X_train, y_train)
        results[name] = {'model': model, 'cv_mean': cv_scores.mean()}
    
    best_name = max(results, key=lambda x: results[x]['cv_mean'])
    return results, best_name

def evaluate_and_plot(results, best_name, X_test, y_test):
    print(f"\n📊 Evaluating {best_name}...")
    
    model = results[best_name]['model']
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    print(f"   Accuracy: {acc:.3f}")
    print(f"   F1-Score: {f1:.3f}")
    print(f"   ROC AUC: {auc:.3f}")
    
    # Create visualization
    Path("figures").mkdir(exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Model comparison
    names = list(results.keys())
    scores = [results[n]['cv_mean'] for n in names]
    axes[0].bar(names, scores, color=['#3498DB', '#E74C3C', '#2ECC71'])
    axes[0].set_ylabel('CV AUC')
    axes[0].set_title('Model Comparison')
    axes[0].set_ylim([0.7, 1.0])
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1])
    axes[1].set_title('Confusion Matrix')
    axes[1].set_ylabel('True')
    axes[1].set_xlabel('Predicted')
    
    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[2].plot(fpr, tpr, label=f'AUC = {auc:.3f}')
    axes[2].plot([0, 1], [0, 1], 'k--')
    axes[2].set_xlabel('False Positive Rate')
    axes[2].set_ylabel('True Positive Rate')
    axes[2].set_title('ROC Curve')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig('figures/model_results.png', dpi=300, bbox_inches='tight')
    print("   ✅ Saved: figures/model_results.png")
    
    # Save model
    Path("models").mkdir(exist_ok=True)
    pickle.dump(model, open('models/best_model.pkl', 'wb'))
    
    return acc, f1, auc

if __name__ == "__main__":
    print("="*60)
    print("Drug-Target Interaction Prediction")
    print("="*60)
    
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"\nTrain: {len(y_train):,}, Test: {len(y_test):,}")
    
    results, best_name = train_models(X_train, y_train)
    acc, f1, auc = evaluate_and_plot(results, best_name, X_test, y_test)
    
    print("\n" + "="*60)
    print("✅ Training complete!")
    print("="*60)
    print(f"\nBest Model: {best_name}")
    print(f"Test Accuracy: {acc:.3f}")
    print(f"Test AUC: {auc:.3f}")
