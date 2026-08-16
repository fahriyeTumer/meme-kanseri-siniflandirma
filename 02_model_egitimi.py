"""
Meme Kanseri Risk Sınıflandırması - Model Eğitimi, Karşılaştırma ve Değerlendirme
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              confusion_matrix, classification_report, roc_curve, roc_auc_score)

plt.rcParams['figure.dpi'] = 120
sns.set_style("whitegrid")
RANDOM_STATE = 42

# ---- Veriyi Yükle ----
X = pd.read_csv('X.csv')
y = pd.read_csv('y.csv').squeeze()

# ---- Train / Test Split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"Eğitim seti: {X_train.shape}, Test seti: {X_test.shape}")

# ---- Ölçekleme ----
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---- Modeller ----
models = {
    "Lojistik Regresyon": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Karar Ağacı": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Rastgele Orman": RandomForestClassifier(random_state=RANDOM_STATE),
    "Destek Vektör Makinesi": SVC(probability=True, random_state=RANDOM_STATE),
}

# ---- 5-Fold Stratified Cross Validation ----
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='accuracy')
    cv_results[name] = scores
    print(f"{name}: CV Ortalama Accuracy = {scores.mean():.4f} (+/- {scores.std():.4f})")

plt.figure(figsize=(9,5))
cv_df = pd.DataFrame(cv_results)
sns.boxplot(data=cv_df, palette='viridis')
plt.title('5-Fold Çapraz Doğrulama ile Model Karşılaştırması (Accuracy)')
plt.ylabel('Accuracy')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('gorseller/05_model_karsilastirma_cv.png')
plt.close()

# ---- Rastgele Orman için GridSearchCV ----
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 5, 10, 15],
    'min_samples_split': [2, 5, 10],
}
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE),
    param_grid=param_grid, cv=cv, scoring='f1', n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)
print("\nEn iyi hiperparametreler (Rastgele Orman):", grid_search.best_params_)
print("En iyi CV F1 skoru:", grid_search.best_score_)
best_rf = grid_search.best_estimator_

# ---- Lojistik Regresyon için GridSearchCV ----
lr_param_grid = {'C': [0.01, 0.1, 1, 10, 100]}
lr_grid = GridSearchCV(LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
                        lr_param_grid, cv=cv, scoring='f1', n_jobs=-1)
lr_grid.fit(X_train_scaled, y_train)
best_lr = lr_grid.best_estimator_
print("\nEn iyi hiperparametreler (Lojistik Regresyon):", lr_grid.best_params_)

# ---- Final Değerlendirme ----
final_models = {
    "Lojistik Regresyon (Tuned)": best_lr,
    "Rastgele Orman (Tuned)": best_rf,
}

results_table = []
for name, model in final_models.items():
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    results_table.append([name, acc, prec, rec, f1, auc])
    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, target_names=['Kötü Huylu', 'İyi Huylu']))

results_df = pd.DataFrame(results_table, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'])
print("\n=== Final Karşılaştırma Tablosu ===")
print(results_df.to_string(index=False))
results_df.to_csv('final_sonuclar.csv', index=False)

# ---- Confusion Matrix ----
y_pred_rf = best_rf.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Kötü Huylu', 'İyi Huylu'],
            yticklabels=['Kötü Huylu', 'İyi Huylu'])
plt.title('Confusion Matrix - Rastgele Orman (Optimize Edilmiş)')
plt.ylabel('Gerçek Değer')
plt.xlabel('Tahmin Edilen Değer')
plt.tight_layout()
plt.savefig('gorseller/06_confusion_matrix.png')
plt.close()

# ---- ROC Eğrisi ----
plt.figure(figsize=(7,6))
for name, model in final_models.items():
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_score = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.3f})')
plt.plot([0,1],[0,1],'k--', label='Rastgele Tahmin')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Eğrisi Karşılaştırması')
plt.legend()
plt.tight_layout()
plt.savefig('gorseller/07_roc_egrisi.png')
plt.close()

# ---- Feature Importance ----
importances = best_rf.feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(9,6))
sns.barplot(x=feat_imp.values, y=feat_imp.index, hue=feat_imp.index, palette='mako', legend=False)
plt.title('En Önemli 10 Öznitelik (Rastgele Orman Feature Importance)')
plt.xlabel('Önem Skoru')
plt.tight_layout()
plt.savefig('gorseller/08_feature_importance.png')
plt.close()

print("\n✅ Model eğitimi, hiperparametre optimizasyonu ve değerlendirme tamamlandı.")