import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, roc_curve
)

# ==========================================
# 1. LOAD & PRA-PEMROSESAN DATA
# ==========================================
df = pd.read_csv('diabetes_prediction_dataset.csv')
print(f"Jumlah data awal: {len(df):,}")

# Hapus duplikasi untuk mencegah data leakage
df_clean = df.drop_duplicates().reset_index(drop=True)
print(f"Jumlah data bersih: {len(df_clean):,}")

# One-Hot Encoding untuk fitur kategorikal
X = pd.get_dummies(
    df_clean.drop('diabetes', axis=1),
    columns=['gender', 'smoking_history'],
    drop_first=False
)
y = df_clean['diabetes']

# Stratified Split 80:20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==========================================
# 2. PELATIHAN 3 SKENARIO RANDOM FOREST
# ==========================================
models = {
    'RF Default': RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    'RF Tuned (Regularized)': RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_split=10,
        min_samples_leaf=4, random_state=42, n_jobs=-1
    ),
    'RF Tuned + Balanced': RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_split=10,
        min_samples_leaf=4, class_weight='balanced', random_state=42, n_jobs=-1
    )
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    results.append({
        'Model': name,
        'Accuracy': round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred), 4),
        'Recall': round(recall_score(y_test, y_pred), 4),
        'Specificity': round(tn / (tn + fp), 4),
        'F1-Score': round(f1_score(y_test, y_pred), 4),
        'ROC-AUC': round(roc_auc_score(y_test, y_prob), 4),
        'PR-AUC': round(average_precision_score(y_test, y_prob), 4),
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp
    })

print("\n=== HASIL EVALUASI MODEL ===")
print(pd.DataFrame(results).to_string(index=False))

# ==========================================
# 3. VALIDASI SILANG (5-FOLD STRATIFIED CV)
# ==========================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf_tuned = models['RF Tuned (Regularized)']
cv_f1 = cross_val_score(rf_tuned, X_train, y_train, cv=cv, scoring='f1', n_jobs=-1)
cv_roc = cross_val_score(rf_tuned, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
print(f"\n5-Fold CV (RF Tuned) -> F1: {cv_f1.mean():.4f} (+/- {cv_f1.std():.4f}), "
      f"ROC-AUC: {cv_roc.mean():.4f} (+/- {cv_roc.std():.4f})")

# ==========================================
# 4. VISUALISASI UNTUK JURNAL
# ==========================================
plt.rcParams['figure.dpi'] = 150
sns.set_theme(style="whitegrid")

# Gambar 1: EDA (Distribusi Kelas, HbA1c, dan Glukosa Darah)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
counts = df_clean['diabetes'].value_counts()
bars = axes[0].bar(['Non-Diabetes (0)', 'Diabetes (1)'], counts.values, color=['#2b6cb0', '#e53e3e'], width=0.55)
axes[0].set_title('Distribusi Kelas Target (N = 96.146)', fontweight='bold')
axes[0].set_ylabel('Jumlah Sampel')
for bar, val in zip(bars, counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1500,
                 f'{val:,}\n({val/len(df_clean)*100:.2f}%)', ha='center', fontsize=9, fontweight='bold')
axes[0].set_ylim(0, 102000)

sns.boxplot(data=df_clean, x='diabetes', y='HbA1c_level', palette=['#2b6cb0', '#e53e3e'], ax=axes[1], width=0.5)
axes[1].set_title('Distribusi Kadar HbA1c per Kelas', fontweight='bold')
axes[1].set_xticklabels(['Non-Diabetes', 'Diabetes'])
axes[1].set_xlabel('')

sns.boxplot(data=df_clean, x='diabetes', y='blood_glucose_level', palette=['#2b6cb0', '#e53e3e'], ax=axes[2], width=0.5)
axes[2].set_title('Distribusi Glukosa Darah per Kelas', fontweight='bold')
axes[2].set_xticklabels(['Non-Diabetes', 'Diabetes'])
axes[2].set_xlabel('')

plt.tight_layout()
plt.savefig('gambar1_eda_diabetes.png', bbox_inches='tight')
plt.close()

# Gambar 2: Confusion Matrix & Kurva ROC
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
sns.heatmap(confusion_matrix(y_test, rf_tuned.predict(X_test)), annot=True, fmt=',', cmap='Blues',
            cbar=False, ax=axes[0], xticklabels=['Pred: Non-DM', 'Pred: DM'], yticklabels=['Aktual: Non-DM', 'Aktual: DM'])
axes[0].set_title('Confusion Matrix: RF Tuned', fontweight='bold')

rf_bal = models['RF Tuned + Balanced']
sns.heatmap(confusion_matrix(y_test, rf_bal.predict(X_test)), annot=True, fmt=',', cmap='OrRd',
            cbar=False, ax=axes[1], xticklabels=['Pred: Non-DM', 'Pred: DM'], yticklabels=['Aktual: Non-DM', 'Aktual: DM'])
axes[1].set_title('Confusion Matrix: RF Tuned + Balanced', fontweight='bold')

for (name, model), color, ls in zip(models.items(), ['#718096', '#2b6cb0', '#e53e3e'], ['--', '-', '-']):
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[2].plot(fpr, tpr, label=f'{name} (AUC = {roc_auc_score(y_test, y_prob):.4f})', color=color, linestyle=ls, linewidth=2)
axes[2].plot([0, 1], [0, 1], 'k:', linewidth=1)
axes[2].set_title('Perbandingan Kurva ROC', fontweight='bold')
axes[2].set_xlabel('False Positive Rate')
axes[2].set_ylabel('True Positive Rate')
axes[2].legend(loc='lower right', fontsize=8.5)

plt.tight_layout()
plt.savefig('gambar2_evaluasi_rf.png', bbox_inches='tight')
plt.close()

# Gambar 3: Feature Importance
importances = pd.Series(rf_tuned.feature_importances_, index=X.columns).sort_values(ascending=False).head(8)
fig, ax = plt.subplots(figsize=(9, 4.8))
bars = ax.barh(importances.index[::-1], importances.values[::-1] * 100, color='#2b6cb0')
ax.set_title('8 Fitur Paling Berpengaruh (Random Forest Tuned)', fontweight='bold')
ax.set_xlabel('Feature Importance (%)')
for bar, val in zip(bars, importances.values[::-1] * 100):
    ax.text(val + 0.8, bar.get_y() + bar.get_height()/2, f'{val:.2f}%', va='center', fontweight='bold')
ax.set_xlim(0, 58)

plt.tight_layout()
plt.savefig('gambar3_feature_importance.png', bbox_inches='tight')
plt.close()