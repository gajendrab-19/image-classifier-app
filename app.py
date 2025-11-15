from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from pymongo import MongoClient
from datetime import datetime
from bson.objectid import ObjectId
from dotenv import load_dotenv
import os as _os

# load .env if present
load_dotenv()

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# load model (will download weights first run)
model = MobileNetV2(weights='imagenet')

# MongoDB connection (either from environment or hardcoded)
MONGO_URI = _os.getenv("MONGO_URI") or "mongodb+srv://gajendrab598_db_user:li3GnIVch5ldn1XF@cluster0.flkgaei.mongodb.net/?appName=Cluster0"
client = MongoClient(MONGO_URI)
db = client.image_classifier_db
collection = db.predictions

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded", 400

    file = request.files['file']
    if file.filename == '':
        return "No file selected", 400

    # Save file with timestamp prefix to avoid collisions
    ts = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    safe_name = f"{ts}_{file.filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
    file.save(filepath)

    # Preprocess image and predict
    img = image.load_img(filepath, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    preds = model.predict(x)
    decoded = decode_predictions(preds, top=3)[0]
    results = [(d[1], float(d[2])) for d in decoded]

    # Save to MongoDB and capture inserted id
    doc = {
        "filename": safe_name,
        "predictions": results,
        "timestamp": datetime.utcnow(),
        "feedback": None  # empty initially
    }
    try:
        res = collection.insert_one(doc)
        inserted_id = str(res.inserted_id)
    except Exception as e:
        print("MongoDB write failed:", e)
        inserted_id = None

    # send results and prediction_id to template so feedback can be linked
    return render_template('result.html', results=results, filename=safe_name, prediction_id=inserted_id)

@app.route('/feedback', methods=['POST'])
def feedback():
    # Expect form fields: prediction_id, feedback_label ('correct' or 'wrong'), comment (optional)
    prediction_id = request.form.get('prediction_id')
    feedback_label = request.form.get('feedback_label')
    comment = request.form.get('comment', '').strip()

    if not prediction_id or not feedback_label:
        return "Missing feedback data", 400

    try:
        oid = ObjectId(prediction_id)
    except Exception as e:
        return "Invalid prediction id", 400

    feedback_doc = {
        "label": feedback_label,
        "comment": comment if comment else None,
        "timestamp": datetime.utcnow()
    }

    # Update the prediction document with feedback
    try:
        collection.update_one({"_id": oid}, {"$set": {"feedback": feedback_doc}})
    except Exception as e:
        print("MongoDB update failed:", e)
        return "Failed to save feedback", 500

    return redirect(url_for('thanks'))

@app.route('/thanks')
def thanks():
    return render_template('thanks.html')

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)
