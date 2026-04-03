"""
server.py
=========
Flask web server that bridges the dashboard with the Python ML pipeline.

Usage
-----
    pip install flask
    python server.py

Then open: http://localhost:5000
"""

import os, sys, tempfile, traceback
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

ALLOWED_EXTENSIONS = {'mp3', 'wav', 'ogg', 'flac', 'm4a', 'npy'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Serve the dashboard."""
    return send_from_directory('dashboard', 'index.html')


@app.route('/analyse', methods=['POST'])
def analyse():
    """
    POST /analyse
    Body: multipart/form-data  →  file: <audio file>
    Returns JSON:
    {
        "bpm": 128.4,
        "label": "fast",
        "probabilities": {"slow": 0.02, "medium": 0.11, "fast": 0.87},
        "features": { ... },
        "error": null
    }
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    f = request.files['file']
    if f.filename == '':
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(f.filename):
        return jsonify({"error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    # Save to temp file
    suffix = '.' + f.filename.rsplit('.', 1)[1].lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        f.save(tmp.name)
        tmp_path = tmp.name

    try:
        from src.signal_processor  import SignalProcessor
        from src.feature_extractor import FeatureExtractor
        from src.ml_classifier     import TempoClassifier, MODEL_PATH
        from src.audio_generator   import SAMPLE_RATE

        processor = SignalProcessor()
        extractor = FeatureExtractor()

        # Load audio
        if suffix == '.npy':
            audio, sr = processor.load_npy(tmp_path)
        else:
            audio, sr = processor.load_audio(tmp_path)

        # Run pipeline
        analysis = processor.process(audio, sr)
        fv       = extractor.extract(analysis)
        X        = fv.to_array().reshape(1, -1)

        # Load classifier
        clf = TempoClassifier()
        if not os.path.exists(MODEL_PATH):
            return jsonify({"error": "Model not trained yet. Run: python main.py train"}), 500
        clf.load(MODEL_PATH)

        label, probs = clf.predict_single(X.flatten())

        # Build feature dict for dashboard display
        features = {
            "bpm":            round(float(analysis.bpm_estimated), 1),
            "beat_count":     int(len(analysis.beat_times)),
            "duration_s":     round(float(len(audio) / sr), 2),
        }

        # Try to pull extra features from the feature vector if available
        try:
            d = fv.__dict__
            if 'spectral_centroid_mean' in d:
                features['spectral_centroid'] = round(float(d['spectral_centroid_mean']), 1)
            if 'onset_strength_mean' in d:
                features['onset_strength']    = round(float(d['onset_strength_mean']), 3)
            if 'spectral_rolloff_mean' in d:
                features['spectral_rolloff']  = round(float(d['spectral_rolloff_mean']), 1)
            if 'mfcc_mean' in d and d['mfcc_mean'] is not None:
                features['mfcc1_mean']        = round(float(np.atleast_1d(d['mfcc_mean'])[0]), 1)
            if 'beat_regularity' in d:
                features['beat_regularity']   = round(float(d['beat_regularity']), 4)
        except Exception:
            pass

        return jsonify({
            "bpm":           round(float(analysis.bpm_estimated), 1),
            "label":         label,
            "probabilities": {k: round(float(v), 4) for k, v in probs.items()},
            "features":      features,
            "filename":      f.filename,
            "error":         None
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


if __name__ == '__main__':
    print("\n🎵  Music Tempo Classifier — Web Server")
    print("   Open in browser: http://localhost:5000\n")
    app.run(debug=True, port=5000)