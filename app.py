from flask import Flask, render_template, request
import os
import numpy as np
from keras.applications.resnet50 import (
    ResNet50,
    preprocess_input,
    decode_predictions
)
from keras.preprocessing import image

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load pretrained ResNet50 model
model = ResNet50(weights='imagenet')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    if 'image' not in request.files:
        return "No image uploaded"

    file = request.files['image']

    if file.filename == '':
        return "No selected file"

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Load image
    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Prediction
    predictions = model.predict(img_array)

    result = decode_predictions(predictions, top=1)[0][0]

    prediction = f"{result[1].replace('_', ' ').title()} ({float(result[2])*100:.2f}%)"

    return render_template(
        'index.html',
        prediction=prediction,
        image_path='/' + filepath
    )

if __name__ == '__main__':
    app.run(debug=True)