import os
import pickle
import numpy as np
from pathlib import Path
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing import image

# 🌟 FIX BUG: Menggunakan alias eksplisit agar tidak terjadi bentrok namespace modul
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# =====================================================================
# ⚙️ KONFIGURASI ENGINE WEB CBIR (MOBILETNETV2 CONFIGURATION)
# =====================================================================
MODEL_PATH = 'mobilenetv2_best_model.h5'
FEATURES_PATH = 'mobilenetv2_database_index.pickle'

# Mematikan kompilasi optimasi training karena web hanya bertindak sebagai server inference (Read-Only)
# model = load_model(MODEL_PATH, compile=False)
# Siasat untuk mengelabui Keras versi lama agar mengabaikan argumen quantization
from tensorflow.keras.layers import Dense

class SafeDense(Dense):
    def __init__(self, **kwargs):
        kwargs.pop('quantization_config', None) # Buang parameter yang bikin crash
        super().__init__(**kwargs)

# Muat model dengan mendaftarkan SafeDense sebagai pengganti Dense asli
model = load_model(
    MODEL_PATH, 
    compile=False, 
    custom_objects={'Dense': SafeDense}
)

# Memotong arsitektur tepat di kepala fitur CBIR (Output: 1280-dimensional vector)
feature_extractor = Model(
    inputs=model.input,
    outputs=model.get_layer('cbir_feature_extractor').output
)

# Memuat pangkalan data biner galeri gambar dari Drive/Lokal
with open(FEATURES_PATH, 'rb') as f:
    database = pickle.load(f)

print(f"✅ CBIR Engine Aktif! Berhasil memuat {len(database['features'])} data vektor galeri.")


def load_initial_collections():
    """Membuat katalog awal produk e-commerce untuk ditampilkan di Landing Page"""
    catalog_root = Path('static/catalog')
    price_map = {
        'Backpack': 'Rp 299.000',
        'Jeans': 'Rp 159.000',
        'Shoes': 'Rp 499.000',
        'Sofa': 'Rp 2.499.000',
        'T-shirt': 'Rp 99.000'
    }
    collections = []
    if catalog_root.exists():
        for category_dir in sorted(catalog_root.iterdir(), key=lambda p: p.name.lower()):
            if category_dir.is_dir():
                image_files = sorted(
                    [p for p in category_dir.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
                )
                items = []
                for img in image_files[:5]:
                    items.append({
                        'image_url': f'/static/catalog/{category_dir.name}/{img.name}',
                        'title': img.stem.replace('_', ' ').title(),
                        'price': price_map.get(category_dir.name, 'Rp 199.000')
                    })
                if items:
                    collections.append({'category': category_dir.name, 'products': items})
    return collections

initial_collections = load_initial_collections()


def extract_features_from_query(img_path, feature_model):
    """Memproses gambar kueri baru dan mengekstraknya menjadi koordinat vektor 1D"""
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded_img_array = np.expand_dims(img_array, axis=0)
    
    # 🌟 FIX: Menggunakan fungsi normalisasi skala piksel [-1, 1] murni milik MobileNetV2
    preprocessed_img = mobilenet_preprocess(expanded_img_array) 
    
    # Ekstraksi Fitur via Model Ekstraktor
    features = feature_model.predict(preprocessed_img, verbose=0)
    flattened_features = features.flatten()
    
    return flattened_features


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', initial_collections=initial_collections)


@app.route('/search', methods=['POST'])
def search():
    """Endpoint utama pencarian visual (Visual Search API)"""
    if 'query_img' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
        
    file = request.files['query_img']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Pastikan folder static/temp tersedia untuk menampung preview gambar kueri sementara
    os.makedirs(os.path.join('static', 'temp'), exist_ok=True)
    temp_path = os.path.join('static', 'temp', 'temp_query.jpg')
    file.save(temp_path)

    try:
        # 1. Ekstraksi fitur gambar kueri secara real-time
        query_vector = extract_features_from_query(temp_path, feature_extractor)

        # 2. Hitung tingkat kemiripan kosinus terhadap seluruh data di database galeri
        db_features = np.array(database['features'])
        similarities = cosine_similarity([query_vector], db_features)[0]

        # 3. Urutkan dari nilai kosinus tertinggi dan ambil Top-5 peringkat teratas
        top_indices = np.argsort(similarities)[::-1][:5]
        
        results = []
        for idx in top_indices:
            raw_path = database['image_paths'][idx]
            path_dir, file_name = os.path.split(raw_path)
            class_name = os.path.basename(path_dir)
            
            # Memastikan routing URL file static sesuai dengan folder lokal server Flask Anda
            image_url = f'/static/catalog/{class_name}/{file_name}'

            results.append({
                'image_url': image_url,
                'score': float(similarities[idx]),
                'label': database['labels'][idx].upper()
            })

        return jsonify({
            'query_image_url': '/' + temp_path.replace('\\', '/'),
            'results': results
        })

    except Exception as e:
        return jsonify({'error': f'Gagal memproses visual search. Detail: {str(e)}'}), 500

# LOCAL ONLY
# if __name__ == '__main__':
#     # Mematikan use_reloader agar model tensorflow tidak me-load dua kali di memori
#     app.run(debug=True, port=5000, use_reloader=False)

if __name__ == '__main__':
    # Railway akan memberikan PORT secara dinamis lewat environment variable
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False, use_reloader=False)