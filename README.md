# Turkish Photo Search (TPS)

Cihaz galerisindeki fotoğrafları **tamamen çevrimdışı** ve **Türkçe doğal dil sorgularıyla** aramanızı sağlayan Android uygulaması.

![Platform](https://img.shields.io/badge/Platform-Android-3DDC84?logo=android&logoColor=white)
![Language](https://img.shields.io/badge/Language-Kotlin-7F52FF?logo=kotlin&logoColor=white)
![UI](https://img.shields.io/badge/UI-Jetpack%20Compose-4285F4?logo=jetpackcompose&logoColor=white)
![Inference](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED)
![Release](https://img.shields.io/badge/Release-v2.0.0-10B981)

---

## Özellikler

* **Çevrimdışı Çalışma:** Tüm indeksleme ve arama işlemleri cihaz üzerinde çalışır, internet gerekmez.
* **Türkçe Anlamsal Arama:** Dosya adlarına bağlı kalmadan *"insan yüzü"*, *"güneşli sahilde köpek"* gibi ifadelerle fotoğraf bulur.
* **Klasör Bazlı İndeksleme:** Seçilen galeri klasörünü başlat/durdur desteği ve canlı ilerleme durumuyla indeksler.
* **Sade Arayüz:** Sonuç ızgarasında sıralama (`#1`, `#2`...), tam ekran görünümde dosya adı ve benzerlik skoru gösterilir.

---

## Nasıl Çalışır? (v2.0.0)

* **Model:** `google/siglip-base-patch16-256-multilingual` (INT8 kuantize, ONNX Runtime).
* **Tokenizer:** Harici C++ bağımlılığı olmadan saf Kotlin ile yazılmış, Unigram + Viterbi tokenizer.
* **Arama Motoru:** 768 boyutlu L2 normalize vektörler üzerinde Sigmoid olasılık skorlaması ve alakasız sonuçları eleyen adaptif eşikleme.

---

## Teknolojiler

* **Android & UI:** Kotlin, Jetpack Compose (Material 3), Coroutines, StateFlow, Coil
* **ML & Veri:** ONNX Runtime Android, Room Database, MediaStore API
* **Model Export:** Python, PyTorch, Hugging Face `transformers`

---

## Kurulum ve Derleme

INT8 ONNX modelleri (`siglip_text_int8.onnx`, `siglip_vision_int8.onnx`), `siglip_vocab.tsv` ve `siglip_config.json` dosyaları `app/src/main/assets/` altında bulunmalıdır.

```powershell
# Birim testlerini çalıştır
.\gradlew testDebugUnitTest

# Debug APK derle
.\gradlew assembleDebug

# Release APK derle
.\gradlew assembleRelease
```

---

## Proje Yapısı

```text
app/src/
├── main/
│   ├── assets/                          # SigLIP INT8 ONNX modelleri, vocab ve config
│   └── java/com/example/turkishphotosearch/
│       ├── MainActivity.kt              # Compose UI, galeri ızgarası ve tam ekran görünüm
│       ├── ui/                          # GalleryViewModel, GalleryUiState ve tema
│       ├── data/                        # MediaStore okuyucu, Room veritabanı ve DAO
│       └── ml/
│           ├── OnnxEmbeddingEngine.kt   # ONNX oturum yönetimi ve 256x256 görsel ön işleme
│           ├── SiglipTokenizer.kt       # Saf Kotlin Unigram + Viterbi Türkçe tokenizer
│           ├── SemanticSearchEngine.kt  # Sigmoid skorlama ve adaptif eşikleme
│           └── VectorMath.kt            # Kosinüs benzerliği ve L2 normalizasyon
└── test/                                # Tokenizer ve adaptif arama testleri
```
## Uygulama Görüntüleri 
<img width="799" height="1599" alt="1tps" src="https://github.com/user-attachments/assets/8701c230-9b14-4823-8cf5-0093a249d81a" />
<img width="798" height="1600" alt="2tps" src="https://github.com/user-attachments/assets/2959a134-9f73-4f49-bb51-e317b48148ee" />
<img width="794" height="1600" alt="3tps" src="https://github.com/user-attachments/assets/875352dc-8a5c-4b0d-b09c-47ae1ca58ffa" />
<img width="792" height="1600" alt="4tps" src="https://github.com/user-attachments/assets/10b9a36e-b63c-4fe9-9692-d440532870ab" />
