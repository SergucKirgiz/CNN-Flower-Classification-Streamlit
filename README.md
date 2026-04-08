# 🌸 FloraAI: Görüntü İşleme Tabanlı Çiçek Sınıflandırma

FloraAI, derin öğrenme (Deep Learning) teknikleri kullanılarak geliştirilmiş, dijital fotoğraflar üzerinden çiçek türlerini otomatik olarak tanıyan bir web uygulamasıdır. 

Bu proje, **Evrişimli Sinir Ağları (CNN)** mimarisi kullanılarak eğitilmiş ve **Streamlit** kütüphanesi ile kullanıcı dostu bir arayüze dönüştürülmüştür.

## 🚀 Özellikler
* **5 Farklı Sınıf:** Papatya, Karahindiba, Gül, Ayçiçeği ve Lale türlerini ayırt edebilir.
* **Anlık Analiz:** Yüklenen görselleri saniyeler içinde işler ve tahmin sonuçlarını üretir.
* **Güven Skoru:** Yapay zekanın tahmini konusunda ne kadar "emin" olduğunu yüzde (%) bazında gösterir.
* **Responsive Arayüz:** Hem bilgisayarda hem de mobil cihazlarda sorunsuz çalışır.

## 🛠️ Kullanılan Teknolojiler
* **Python:** Ana programlama dili.
* **TensorFlow / Keras:** Model mimarisi ve eğitim süreci.
* **Streamlit:** Web arayüzü ve dağıtım (deployment).
* **NumPy & Pillow:** Görüntü işleme ve veri manipülasyonu.

## 📂 Dosya Yapısı
* `app.py`: Streamlit arayüz kodu ve modelin entegrasyonu.
* `flower_model.keras`: Eğitilmiş CNN model dosyası.
* `requirements.txt`: Uygulamanın çalışması için gerekli kütüphaneler.
* `README.md`: Proje dökümantasyonu.

## 💻 Yerel Kurulum (Local Setup)
Projeyi kendi bilgisayarınızda çalıştırmak isterseniz:

1. Bu depoyu (repository) klonlayın.
2. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
Uygulamayı başlatın:

Bash
streamlit run app.py
📊 Model Performansı
Model, Google Colab üzerinde GPU hızlandırıcı kullanılarak eğitilmiştir. Eğitim sürecinde aşırı öğrenmeyi (overfitting) engellemek adına Dropout katmanları ve Data Augmentation teknikleri uygulanmıştır.

## 📊 Veri Seti
Bu projede kullanılan çiçek fotoğrafları Kaggle üzerindeki "Flowers Recognition" veri setinden alınmıştır. 
Veri setine aşağıdaki bağlantıdan ulaşabilirsiniz:

👉 [Kaggle: Flowers Recognition Dataset](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)

*Not: Veri seti boyutu büyük olduğu için projeye dahil edilmemiştir. Projeyi yerelinizde çalıştırmak isterseniz verileri indirip `data/` klasörü altına yerleştirmeniz gerekmektedir.*