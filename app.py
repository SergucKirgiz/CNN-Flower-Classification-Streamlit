import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
st.set_page_config(page_title="FloraAI - Akıllı Çiçek Tanıma",page_icon="🌸")
st.title("FloraAI - Görüntü İşleme Tabanlı Çiçek Sınıflandırma")
st.markdown("""### Yapay Zeka ile Bitki Türü Analizi
Bu uygulama, **Evrişimli Sinir Ağları (CNN)** kullanarak yüklediğiniz görseller üzerinden 
çiçek türlerini yüksek doğrulukla analiz eder.
""")

@st.cache_resource
def model_yukle():
    model = load_model("model/flower_model.keras")
    return model
model = model_yukle()

sinifler = ["Papatya" , "Karahindiba" , "Gül" , "Ayçiçeği" , "Lale"]
st.divider()
yuklenen_dosya = st.file_uploader("Bir çiçek fotoğrafı yükleyin veya sürükleyin" , type=["png","jpg","jpeg"])

if yuklenen_dosya is not None:
    img = Image.open(yuklenen_dosya)
    st.image(img,caption="Yüklenen Fotoğraf")

    img = img.resize((224,224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    if st.button("Analiz Et"):
        tahmin=model.predict(img_array)
        sonuc_index=np.argmax(tahmin)
        sonuc=sinifler[sonuc_index]
        olasilik = np.max(tahmin) * 100
        st.success(f"Tahmin: **{sonuc}**")
        st.info(f"Model Güveni: **%{olasilik:.2f}**")