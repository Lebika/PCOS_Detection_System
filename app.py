from flask import Flask, request, jsonify, render_template
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from PIL import Image
import joblib

app = Flask(__name__)

# Load your trained models
image_model = load_model('pcos_model.h5')
symptom_model = joblib.load('pcos_model_reduced.pkl')
scaler = joblib.load('scaler_reduced.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/signup')
def signup():
    return render_template('signup.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/detectpcos')
def detectpcos():
    return render_template('detectpcos.html')

@app.route('/detectpcoswithsymptoms')
def detectpcoswithsymptoms():
    return render_template('detectpcoswithsymptoms.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        # Process image file
        img = Image.open(file.stream).convert('RGB')
        img = img.resize((150, 150))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array.astype('float32') / 255.0

        # Predict with the image model
        prediction = image_model.predict(img_array)
        class_index = np.round(prediction[0][0]).astype(int)
        class_label = 'PCOS' if class_index == 1 else 'Normal'
        confidence = prediction[0][0] * 100 if class_index == 1 else (1 - prediction[0][0]) * 100

        return jsonify({
            'prediction': class_label,
            'confidence': f'{confidence:.2f}%'
        })

    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500

@app.route('/predict_pcos_symptoms', methods=['POST'])
def predict_pcos_symptoms():
    try:
        # Get JSON data from the POST request
        data = request.json
        print(f"Received data: {data}")  # Log received data

        # Extract the updated symptoms data
        symptoms = [
            data['age'],
            data['weight'],
            data['height'],
            data['hb'],              # Hb (Hemoglobin) added
            data['cycle_length'],
            data['pregnant']          # Pregnant status added (0 for No, 1 for Yes)
        ]
        print(f"Extracted symptoms: {symptoms}")  # Log extracted symptoms

        # Convert to NumPy array and scale
        input_data = np.array(symptoms).reshape(1, -1)
        print(f"Input data shape: {input_data.shape}")  # Log input data shape

        scaled_data = scaler.transform(input_data)
        print(f"Scaled data: {scaled_data}")  # Log scaled data

        # Predict with the symptoms model
        prediction = symptom_model.predict(scaled_data)
        print(f"Prediction: {prediction}")  # Log prediction result

        # Convert prediction result to a readable format
        result = 'PCOS Positive' if prediction[0] == 1 else 'PCOS Negative'

        return jsonify({'prediction': result})

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
