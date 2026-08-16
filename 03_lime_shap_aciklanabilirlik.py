"""
Amaç:
    Göğüs kanseri veri seti üzerinde bir sınıflandırma modeli eğitmek ve
    model tahminlerini LIME ve SHAP yöntemleri ile açıklamak.

NOT: Bu script'i kendi bilgisayarınızda çalıştırın (Claude'un ortamında internet
erişimi olmadığı için lime/shap kütüphaneleri kurulamadı).

Kurulum:
    pip install pandas numpy matplotlib scikit-learn lime shap
"""

# 1. Gerekli kütüphanelerin yüklenmesi
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from lime.lime_tabular import LimeTabularExplainer
import shap

# 2. Veri setinin yüklenmesi
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")
class_names = data.target_names
print(f"Veri boyutu: {X.shape}")
print(f"Sınıflar: {class_names}")

# 3. Verinin eğitim ve test olarak ayrılması
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Eğitim veri boyutu: {X_train.shape}")
print(f"Test veri boyutu: {X_test.shape}")

# 4. Verinin ölçeklenmesi
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)

# 5. Random Forest modelinin eğitilmesi
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 6. Model performansının değerlendirilmesi
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")
print(classification_report(y_test, y_pred, target_names=class_names))

# 7. LIME ile tek bir tahmin açıklama
sample_index = 0
sample = X_test_scaled[sample_index]
sample_original = X_test.iloc[sample_index]
prediction = model.predict([sample])[0]
prediction_proba = model.predict_proba([sample])[0]
print(f"Açıklanacak örnek:\n{sample_original}")
print(f"Model tahmini: {class_names[prediction]}")
print(f"Tahmin olasılıkları: {prediction_proba}")

lime_explainer = LimeTabularExplainer(
    training_data=X_train_scaled,
    feature_names=X.columns.tolist(),
    class_names=class_names.tolist(),
    mode="classification",
)
lime_exp = lime_explainer.explain_instance(
    data_row=sample, predict_fn=model.predict_proba, num_features=10
)
print("LIME Açıklaması:")
for feature, contribution in lime_exp.as_list():
    print(f"{feature}: {contribution}")

# LIME açıklama grafiğini kaydet (Medium yazısına eklenecek görsel)
fig = lime_exp.as_pyplot_figure()
fig.tight_layout()
fig.savefig("09_lime_aciklama.png", dpi=150)
plt.close(fig)

# 8. SHAP ile özellik katkılarının incelenmesi
shap_explainer = shap.TreeExplainer(model)
shap_values = shap_explainer.shap_values(X_test_scaled)

if isinstance(shap_values, list):
    shap_values_class_1 = shap_values[1]
    expected_value_class_1 = shap_explainer.expected_value[1]
else:
    shap_values_class_1 = shap_values[:, :, 1]
    expected_value_class_1 = shap_explainer.expected_value[1]

# SHAP summary plot'u kaydet (Medium yazısına eklenecek görsel)
shap.summary_plot(shap_values_class_1, X_test_scaled_df, show=False)
plt.tight_layout()
plt.savefig("10_shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

print("\n✅ LIME ve SHAP görselleri kaydedildi: 09_lime_aciklama.png, 10_shap_summary.png")