# Laporan Proyek Machine Learning - Faris Ghina Purohita

## Domain Proyek

Diabetes merupakan salah satu penyakit kronis yang prevalensinya terus meningkat secara global. Deteksi dini terhadap potensi diabetes sangat penting agar penderita dapat segera memperoleh penanganan yang tepat. Penggunaan teknik machine learning dalam memprediksi risiko diabetes memberikan solusi yang efisien dan akurat untuk mendukung pengambilan keputusan dalam dunia medis.

Menurut data dari World Health Organization (WHO), lebih dari 400 juta orang di dunia menderita diabetes, dan jumlah ini terus bertambah setiap tahunnya. Oleh karena itu, pendekatan prediktif berbasis data menjadi sangat penting. Dengan memanfaatkan dataset yang relevan dan model machine learning, kita dapat memetakan individu yang berisiko tinggi dan melakukan intervensi sedini mungkin.

**Referensi:**

World Health Organization. (2021). Diabetes. [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/diabetes

American Diabetes Association. (2020). Standards of Medical Care in Diabetes—2020 Abridged for Primary Care Providers. Clinical Diabetes, vol. 38, no. 1, pp. 10–38. https://doi.org/10.2337/cd20-as01

## Business Understanding
### Problem Statements
- Bagaimana memanfaatkan data kesehatan untuk memprediksi kemungkinan seseorang mengidap diabetes?
- Algoritma machine learning apa yang memberikan akurasi terbaik dalam klasifikasi risiko diabetes?

### Goals

- Mengembangkan model prediktif untuk risiko diabetes menggunakan data kesehatan pasien.
- Mengevaluasi performa beberapa algoritma machine learning untuk menemukan algoritma terbaik dalam memprediksi risiko diabetes.

### Solution statements
Untuk mencapai tujuan proyek, langkah-langkah berikut akan dilakukan:
- Menggunakan tiga algoritma machine learning yaitu Support Vector Machine (SVM), Random Forest dan Logistic Regression
- Mengukur performa setiap model menggunakan metrik seperti Akurasi, Precision, Recall, dan F1 Score untuk memastikan performa yang sesuai dengan kebutuhan.

## Data Understanding
Dataset yang digunakan dalam proyek ini berasal dari [Kaggle - Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset). Dataset ini berisi informasi terkait kondisi pasien yang dapat digunakan untuk memprediksi apakah seseorang memiliki diabetes atau tidak. Dataset ini memiliki **100.000 data** dengan **9 kolom**.

**Exploratory Data Analysis (EDA)**

**1. Deskripsi Variabel**
Melihat 5 informasi pertama dalam dataset dengan menggunakan fungsi `df.head(5)`.

| gender | age | hypertension | heart_disease | smoking_history |  bmi  | HbA1c_level | blood_glucose_level | diabetes |
|--------|-----|--------------|----------------|------------------|-------|--------------|----------------------|----------|
| Female | 80  | 0            | 1              | never            | 25.19 | 6.6          | 140                  | 0        |
| Female | 54  | 0            | 0              | No Info          | 27.32 | 6.6          | 80                   | 0        |
| Male   | 28  | 0            | 0              | never            | 27.32 | 5.7          | 158                  | 0        |
| Female | 36  | 0            | 0              | current          | 23.45 | 5.0          | 155                  | 0        |
| Male   | 76  | 1            | 1              | current          | 20.14 | 4.8          | 155                  | 0        |

Berikut informasi fitur dari dataset menggunakan fungsi `df.info()`. Berikut adalah hasilnya:

| Kolom                  | Tipe Data | Jumlah Data | Deskripsi                                                                 |
|------------------------|-----------|-------------|---------------------------------------------------------------------------|
| gender                | object    | 100,000     | Jenis kelamin pasien.                                                    |
| age                   | float64   | 100,000     | Usia pasien dalam tahun.                                                 |
| hypertension          | int64     | 100,000     | Apakah pasien memiliki hipertensi (0: Tidak, 1: Ya).                     |
| heart_disease         | int64     | 100,000     | Apakah pasien memiliki penyakit jantung (0: Tidak, 1: Ya).               |
| smoking_history       | object    | 100,000     | Riwayat merokok pasien (current, former, never, dll.).                   |
| bmi                   | float64   | 100,000     | Indeks Massa Tubuh pasien.                                               |
| HbA1c_level           | float64   | 100,000     | Tingkat HbA1c (kadar gula darah dalam 3 bulan terakhir).                 |
| blood_glucose_level   | int64     | 100,000     | Tingkat glukosa darah pasien.                                            |
| diabetes              | int64     | 100,000     | Target prediksi (0: Tidak Diabetes, 1: Diabetes).                        |

**2. Melihat Data Duplicate / Missing Value**
Pada kasus dataset ini tidak ditemukan missing value, tetapi ditemukan data duplicate. Terdapat 3854 data duplicate yang dapat mempengaruhi hasil model. Data duplicate dapat diidentifikasi dengan menggunakan fungsi `df.duplicated()`. Adapun metode yang digunakan untuk mengatasi data duplicate adalah dengan menghapusnya dengan fungsi `df.drop_duplicates()`. Setelah menghapus data duplicate, jumlah dataset sekarang sebanyak 96146 data.

**3. Distribusi Usia**
Distribusi usia menunjukkan bahwa dataset mencakup rentang usia yang luas, dari bayi hingga lansia. Sebagian besar data berpusat pada usia 40-60 tahun.

**4. Distribusi BMI**
Indeks Massa Tubuh (BMI) mayoritas berada dalam rentang normal, tetapi ada nilai ekstrim yang signifikan. 

**5. Distribusi Diabetes**
Pada kasus ini menunjukkan bahwa sebagian besar data berada pada kategori tidak diabetes.

**6. Hubungan Fitur dengan Diabetes**
- **Hipertensi dan Diabetes**: Pasien dengan hipertensi lebih cenderung memiliki diabetes dibandingkan yang tidak memiliki hipertensi.
- **HbA1c Level dan Glukosa Darah**: Tingkat HbA1c dan glukosa darah menunjukkan hubungan yang kuat dengan diabetes.
- **Gender dan Riwayat Merokok**: Tidak menunjukkan pengaruh signifikan terhadap prediksi diabetes.

**7. Univariate Analysis**
Univariate adalah cara kita melakukan analisis terhadap **satu jenis (variasi) variabel** saja. Dengan kata lain, analisis univariate merupakan proses untuk mengeksplorasi dan menjelaskan setiap variabel dalam kumpulan data secara terpisah. 
- **Gender**: Pada kasus ini terdapat 56161 perempuan dengan presentase 58.4% dan 39967 laki-laki dengan presentase 61.6%
- **Smoking History**: Pasien yang tidak merokok berjumlah 34398 dengan presentase 35.8%, pasien yang tidak memberikan datanya berjumlah 32887 dengan presentase 34.2%, pasien yang dulu pernah merokok tetapi sudah berhenti berjumlah 9299 dengan presentase 9.7%, pasien yang masih aktif merokok berjumlah 9197 dengan presentase 9.6%, pasien yang mungkin pernah merokok tapi kini tidak lagi berjumlah 6367 dengan presentase 6.6%, dan paseien yang pernah merokok berjumlah 3998 dengan presentase 4.2%

**8. Multivariate Analysis**
Multivariate analysis adalah analisis yang melibatkan lebih dari satu variabel. Dalam kasus ini fitur diabetes 
mengindikasi adanya korelasi terhadap semua fitur.

**Kesimpulan Data Understanding**
- Dataset ini sudah bersih tanpa missing values, tetapi terdapat data duplicate yang perlu dihapus, yang semula data berjumlah 100000 menjadi 96146 setelah hapus data duplicate.
- Variabel kategori (gender, smoking_history) perlu diubah menjadi numerik melalui proses encoding.
- Fitur numerik seperti **age**, **bmi**, dan **blood_glucose_level** menunjukkan distribusi normal dengan beberapa outlier yang perlu diperhatikan.
- Data siap digunakan untuk tahap preprocessing dan modeling.

---

## Data Preparation
Tahapan data preparation dilakukan untuk mempersiapkan dataset sebelum digunakan dalam pelatihan model machine learning. Berikut langkah-langkahnya:

**1. Konversi Variabel Kategori menjadi Variabel Dummy**
Dataset memiliki kolom kategori seperti `gender` dan `smoking_history`, yang perlu diubah menjadi format numerik. Proses ini dilakukan menggunakan **one-hot encoding** dengan fungsi `pd.get_dummies()`.

Hasil konversi:
- Kolom `gender` diubah menjadi `gender_Male` dan `gender_Other`.
- Kolom `smoking_history` diubah menjadi beberapa kolom dummy seperti `smoking_history_current`, `smoking_history_ever`, dan lainnya.

Proses ini memastikan bahwa model machine learning dapat memproses semua data dalam format numerik.

---

**2. Pemisahan Fitur dan Target**
Dataset dipisahkan menjadi dua bagian utama:
- **Fitur (X)**: Semua kolom kecuali target (`diabetes`).
- **Target (y)**: Kolom `diabetes` sebagai label target untuk klasifikasi.

Hasil pemisahan memastikan bahwa input data (X) dan output target (y) dapat digunakan secara terpisah dalam proses pelatihan model.

---

**3. Normalisasi**
Normalisasi data dilakukan menggunakan Min-Max Scaler untuk memastikan semua fitur numerik berada dalam skala yang sama (0 hingga 1). Hal ini penting untuk menghindari bias dalam model yang disebabkan oleh perbedaan skala antar fitur.

Contoh hasil normalisasi:

Fitur seperti `age`, `bmi`, dan `blood_glucose_level` diubah ke rentang nilai 0 hingga 1.

---

**4. Pembagian Data Latih dan Data Uji**
Dataset dibagi menjadi dua bagian:
- **Data latih (80%)**: Digunakan untuk melatih model.
- **Data uji (20%)**: Digunakan untuk mengevaluasi performa model.

Proses pembagian dilakukan dengan memastikan distribusi target tetap seimbang. Distribusi target pada data latih dan uji sebagai berikut:
- **Data latih**: 91.17% Non-Diabetes, 8.82% Diabetes.
- **Data uji**: 91.18% Non-Diabetes, 8.81% Diabetes.
Hasil pembagian data ini memastikan bahwa model dapat dilatih dan diuji secara adil dengan distribusi data yang representatif.
---

**Kesimpulan Data Preparation**
Setelah melalui proses ini, dataset siap digunakan untuk proses modeling:
1. Variabel kategori telah dikonversi menjadi variabel dummy.
2. Semua fitur numerik telah dinormalisasi ke rentang nilai 0 hingga 1.
3. Dataset telah dibagi menjadi data latih dan uji dengan distribusi target yang seimbang.

## Modeling

Pada tahap ini, dilakukan pemodelan data menggunakan berbagai algoritma machine learning untuk memprediksi diabetes. Model yang digunakan meliputi Random Forest, Support Vector Machine (SVM), dan Logistic Regression. Setiap model dievaluasi berdasarkan metrik akurasi, precision, recall, dan F1-score.

---
### 1. Support Vector Machine (SVM)
Support Vector Machine (SVM) adalah algoritma machine learning yang digunakan untuk klasifikasi dan regresi. Algoritma ini bekerja dengan mencari hyperplane yang memisahkan data menjadi dua kelas dengan margin terbesar. Parameter yang digunakan pada SVM kali ini adalah parameter bawaan.

- **Parameter**:
  - `random_state=42` : untuk memastikan hasil training dan prediksi tetap konsisten.
- **Hasil Evaluasi**:
  - **Accuracy:** 0.960634   
  - **Precision:** 0.961976  
  - **Recall:** 0.786681  
  - **F1-Score:** 0.849693 

**Kelebihan**:
1. Mampu menangani dataset dengan dimensi tinggi.
2. Tidak sensitif terhadap outlier.
3. Dapat digunakan untuk klasifikasi dan regresi.

**Kekurangan**:
1. Sulit untuk memilih kernel dan parameter lainnya.
2. Sensitif terhadap outlier.
3. Membutuhkan banyak waktu komputasi untuk pelatihan.

**Cara Kerja**:
1. SVM mencari hyperplane yang memisahkan dua kelas dengan jarak terbesar (margin) dari data terdekat.
2. Jika data tidak dapat dipisahkan secara langsung, SVM menggunakan kernel untuk mengubah data ke dimensi yang lebih tinggi, di mana pemisahan dapat dilakukan.
---

### 2. Random Forest
Random Forest adalah model ensemble yang menggabungkan banyak pohon keputusan untuk menghasilkan prediksi yang lebih akurat dan stabil.

- **Parameter**:
  - `random_state=42` : untuk konsistensi hasil.
- **Hasil Evaluasi**:
  - **Accuracy:** 0.968435   
  - **Precision:** 0.950459  
  - **Recall:** 0.844750  
  - **F1-Score:** 0.889020

**Kelebihan**:
- Tahan terhadap overfitting.
- Dapat menangani dataset besar dan kompleks.

**Kekurangan**:
- Kurang interpretatif.
- Membutuhkan sumber daya komputasi yang lebih tinggi.

#### **Cara Kerja**:
1. Dataset dibagi menjadi beberapa subset secara acak.
2. Setiap subset digunakan untuk melatih pohon keputusan independen.
3. Prediksi akhir ditentukan melalui voting mayoritas dari semua pohon.
---

### 3. Logistic Regression
Logistic Regression digunakan untuk klasifikasi biner, namun dapat diperluas ke klasifikasi multikelas. Model ini menggunakan sigmoid function untuk mengubah keluaran linier menjadi probabilitas. Model ini sederhana dan cepat, namun mungkin tidak terlalu kuat pada dataset yang lebih kompleks.

- **Parameter**:
  - `random_state=42` : untuk memastikan hasil yang konsisten
- **Hasil Evaluasi**:
  - **Accuracy:** 0.958970  
  - **Precision:** 0.917056  
  - **Recall:** 0.810267 
  - **F1-Score:** 0.854026

**Kelebihan**:
1. Cepat dalam pelatihan dan prediksi.
2. Mudah diinterpretasikan.

**Kekurangan**:
1. Tidak bekerja optimal jika data memiliki pola yang kompleks atau non-linear.

**Cara Kerja**:
1. Model mempelajari hubungan antara fitur input dan target selama pelatihan.
2. Probabilitas diprediksi untuk setiap data.
3. Jika probabilitas lebih tinggi dari ambang batas (default 0.5), data diklasifikasikan sebagai positif (diabetes). Jika tidak, diklasifikasikan sebagai negatif (tidak diabetes).
---

### 6. Model Terbaik
Dari hasil evaluasi, model **Random Forest** memiliki performa terbaik berdasarkan keseimbangan antara akurasi, precision, recall, dan F1-score. Model ini dipilih sebagai model akhir karena performanya yang unggul dan kemampuannya menangani dataset yang kompleks.

## Evaluation

Pada tahap ini, dilakukan evaluasi terhadap performa model berdasarkan metrik **Accuracy, Precision, Recall, dan F1-Score**.
Hasil evaluasi semua model dirangkum dalam tabel berikut:

| Model               | Accuracy  | Precision | Recall   | F1-Score |
|---------------------|-----------|-----------|----------|----------|
| SVM                 | 0.960634  | 0.961976  | 0.786681 | 0.849693 |
| Random Forest       | 0.968435  | 0.950459  | 0.844750 | 0.889020 |
| Logistic Regression | 0.958970  | 0.917056  | 0.810267 | 0.854026 |

1. Accuracy: Mengukur persentase prediksi yang benar.
2. Precision: Mengukur ketepatan prediksi positif.
3. Recall: Mengukur kemampuan model dalam mendeteksi semua kasus positif.
4. F1 Score: Rata-rata harmonis antara precision dan recall.

Berdasarkan tabel di atas, berikut evaluasi dari masing-masing model:

- `Random Forest` menunjukkan performa terbaik secara keseluruhan, dengan accuracy tertinggi sebesar 96.84% serta recall dan F1-score yang tinggi. Nilai recall sebesar 84.47% menandakan bahwa model ini mampu mendeteksi sebagian besar kasus diabetes dengan baik, yang sangat penting untuk aplikasi medis.

- `SVM` memiliki precision tertinggi (96.19%) tetapi recall-nya relatif rendah (78.66%), yang menunjukkan bahwa model ini cenderung memberikan prediksi positif yang akurat, tetapi mungkin melewatkan beberapa kasus diabetes.

- `Logistic Regression` menunjukkan kinerja yang seimbang antara precision dan recall, dengan F1-score yang cukup kompetitif (85.40%). Meskipun akurasinya sedikit lebih rendah dari model lain, model ini tetap menjadi pilihan yang baik untuk interpretasi karena kesederhanaannya.

---
### Kesimpulan
**Model terbaik**: **Random Forest** karena memiliki keseimbangan terbaik antara Akurasi (0.96), Precision (0.95), Recall (0.84), dan F1 Score (0.88).

Model Random Forest dipilih untuk digunakan pada tahap implementasi karena performa terbaiknya dalam mendeteksi diabetes berdasarkan dataset yang digunakan.

