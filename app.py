import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
from sklearn.cluster import KMeans

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load Model
MODEL_PATH = r"c:\Users\Mohamed Rashad\OneDrive\Desktop\image_proccessing\boda final project\model\transfer_model_full.h5"
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")

CLASS_NAMES = {0: 'Dresses', 1: 'Jackets', 2: 'Jeans', 3: 'Shirts', 4: 'Shorts', 5: 'Tshirts'}

COLORS = {
    "White": (255, 255, 255), "Black": (0, 0, 0), "Gray": (128, 128, 128),
    "Red": (255, 0, 0), "Green": (0, 255, 0), "Blue": (0, 0, 255),
    "Yellow": (255, 255, 0), "Beige": (245, 245, 220), "Brown": (165, 42, 42)
}

def get_color_name(rgb):
    min_distance = float('inf')
    closest_color = None
    for name, color_rgb in COLORS.items():
        distance = sum((a - b) ** 2 for a, b in zip(rgb, color_rgb))
        if distance < min_distance:
            min_distance = distance
            closest_color = name
    return closest_color

def extract_dominant_color(image_path, k=3):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (100, 100))
    pixels = img.reshape(-1, 3)
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(pixels)
    
    colors = kmeans.cluster_centers_
    counts = np.bincount(kmeans.labels_)
    sorted_colors = [colors[i] for i in np.argsort(counts)[::-1]]
    
    # Ignore background white if possible
    dominant_color = sorted_colors[0]
    if sum(dominant_color) > 650 and len(sorted_colors) > 1:
        dominant_color = sorted_colors[1]
            
    return get_color_name(dominant_color)

def get_recommendation(color, garment_type):
    # Recommendations adapt based on whether the garment is a Top or Bottom
    tops = ['Tshirts', 'Shirts', 'Jackets']
    bottoms = ['Jeans', 'Shorts']
    
    if garment_type in tops:
        rules = {
            "White": "Blue jeans, black or beige pants.",
            "Black": "White, gray, or light blue jeans.",
            "Blue": "White, beige, or gray pants.",
            "Red": "Black, navy blue, or white pants.",
            "Gray": "Black, navy blue, or white pants.",
            "Green": "Beige, black, or brown pants.",
            "Yellow": "Black, navy blue, or white pants.",
            "Beige": "Navy blue, black, or brown pants.",
            "Brown": "Beige, white, or blue jeans."
        }
        return rules.get(color, "Black or white pants.")
        
    elif garment_type in bottoms:
        rules = {
            "White": "Black, blue, or red top.",
            "Black": "White, gray, or bright colored top.",
            "Blue": "White, black, or light gray top.",
            "Gray": "White, black, or navy blue top.",
            "Brown": "White, beige, or black top."
        }
        return rules.get(color, "White or black T-shirt.")
        
    else: # Dresses
        return "Matching shoes (like white sneakers or black heels) and a complimenting handbag."

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    try:
        # 1. Predict Garment
        img = image.load_img(filepath, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array) # Important for ResNet50 transfer learning
        
        pred_prob = model.predict(img_array, verbose=0)
        pred_class = np.argmax(pred_prob, axis=1)[0]
        garment_type = CLASS_NAMES[pred_class]
        
        # 2. Extract Color
        dominant_color = extract_dominant_color(filepath)
        
        # 3. Recommendation
        recommendation = get_recommendation(dominant_color, garment_type)
        
        return jsonify({
            'garment_type': garment_type,
            'dominant_color': dominant_color,
            'recommendation': recommendation,
            'image_url': f'/static/uploads/{filename}'
        })
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
