"""
Meme Kanseri Risk Sınıflandırması - Veri Hazırlık ve Keşifsel Veri Analizi
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

plt.rcParams['figure.dpi'] = 120
sns.set_style("whitegrid")

os.makedirs('gorseller', exist_ok=True)

# ---- Veri Yükleme ----
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")  # 0 = malignant (kötü huylu), 1 = benign (iyi huylu)

df = X.copy()
df['diagnosis'] = y.map({0: 'Kötü Huylu (Malignant)', 1: 'İyi Huylu (Benign)'})

print("Veri seti boyutu:", X.shape)
print("\nSınıf dağılımı:\n", df['diagnosis'].value_counts())
print("\nEksik değer sayısı:", X.isnull().sum().sum())
print("\nİlk 5 satır:\n", X.head())

missing = X.isnull().sum().sum()
print(f"\nToplam eksik hücre: {missing} (Bu veri setinde eksik veri bulunmamaktadır.)")

# ---- Sınıf Dağılımı Grafiği ----
plt.figure(figsize=(6,4))
sns.countplot(x='diagnosis', data=df, hue='diagnosis', palette=['#e74c3c', '#2ecc71'], legend=False)
plt.title('Hedef Değişken Dağılımı (Tanı)')
plt.xlabel('')
plt.ylabel('Örnek Sayısı')
plt.tight_layout()
plt.savefig('gorseller/01_sinif_dagilimi.png')
plt.close()

# ---- Korelasyon Matrisi (ilk 10 özellik) ----
plt.figure(figsize=(10,8))
corr = X.iloc[:, :10].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', square=True)
plt.title('Özellikler Arası Korelasyon Matrisi (İlk 10 Özellik)')
plt.tight_layout()
plt.savefig('gorseller/02_korelasyon_matrisi.png')
plt.close()

# ---- Aykırı Değer Görselleştirme (Boxplot) ----
plt.figure(figsize=(12,6))
cols_to_plot = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness']
X_scaled_for_plot = (X[cols_to_plot] - X[cols_to_plot].mean()) / X[cols_to_plot].std()
sns.boxplot(data=X_scaled_for_plot, palette='Set2')
plt.title('Seçili Özniteliklerde Aykırı Değer Kontrolü (Standartlaştırılmış)')
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig('gorseller/03_aykiri_deger_boxplot.png')
plt.close()

# ---- Dağılım Grafikleri ----
fig, axes = plt.subplots(1, 3, figsize=(15,4))
for ax, col in zip(axes, ['mean radius', 'mean texture', 'mean concavity']):
    sns.histplot(data=df, x=col, hue='diagnosis', kde=True, ax=ax, palette=['#e74c3c', '#2ecc71'], alpha=0.6)
    ax.set_title(f'{col} Dağılımı')
plt.tight_layout()
plt.savefig('gorseller/04_ozellik_dagilimlari.png')
plt.close()

# Verileri sonraki adımlar için kaydet
X.to_csv('X.csv', index=False)
y.to_csv('y.csv', index=False)

print("\n✅ Veri hazırlık ve EDA tamamlandı. Grafikler 'gorseller' klasörüne kaydedildi.")