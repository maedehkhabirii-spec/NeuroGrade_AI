# ============================================
# NeuroGrade AI - Flask Application (Final)
# ============================================

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os
import logging
from datetime import datetime

# ============================================
# Configuration
# ============================================

class Config:
    MODEL_PATH = 'Models/best_knn_model.pkl'
    SCALER_PATH = 'Models/scaler.pkl'
    FEATURES_PATH = 'Models/feature_names.pkl'
    HOST = '127.0.0.1'
    PORT = 5000
    CLINICAL_FEATURES = ['Gender', 'Age_at_diagnosis', 'Race']
    GENETIC_FEATURES = [
        'IDH1', 'TP53', 'ATRX', 'PTEN', 'EGFR', 'CIC', 'MUC16', 
        'PIK3CA', 'NF1', 'PIK3R1', 'FUBP1', 'RB1', 'NOTCH1', 
        'BCOR', 'CSMD3', 'SMARCA4', 'GRIN2A', 'IDH2', 'FAT4', 'PDGFRA'
    ]
    GENE_DESCRIPTIONS = {
        'IDH1': 'Isocitrate Dehydrogenase 1 | ایزوسیترات دهیدروژناز ۱ - Strong LGG marker',
        'TP53': 'Tumor Protein p53 | پروتئین p53 - Common in astrocytomas',
        'ATRX': 'ATRX Chromatin Remodeler | بازسازی‌کننده کروماتین - LGG indicator',
        'PTEN': 'Phosphatase and Tensin Homolog | همولوگ فسفاتاز - GBM marker',
        'EGFR': 'Epidermal Growth Factor Receptor | گیرنده فاکتور رشد - GBM marker',
        'CIC': 'Capicua Transcriptional Repressor',
        'MUC16': 'Mucin 16 | موسین ۱۶',
        'PIK3CA': 'PI3K Catalytic Subunit Alpha',
        'NF1': 'Neurofibromin 1 | نوروفیبرومین ۱',
        'PIK3R1': 'PI3K Regulatory Subunit 1',
        'FUBP1': 'Far Upstream Element Binding Protein 1',
        'RB1': 'Retinoblastoma 1 | رتینوبلاستوما ۱',
        'NOTCH1': 'Notch Receptor 1 | گیرنده Notch ۱',
        'BCOR': 'BCL6 Corepressor | کورپرسور BCL6',
        'CSMD3': 'CUB and Sushi Multiple Domains 3',
        'SMARCA4': 'SWI/SNF Chromatin Remodeling',
        'GRIN2A': 'Glutamate Ionotropic Receptor NMDA',
        'IDH2': 'Isocitrate Dehydrogenase 2 | ایزوسیترات دهیدروژناز ۲',
        'FAT4': 'FAT Atypical Cadherin 4',
        'PDGFRA': 'PDGF Receptor Alpha | گیرنده PDGF - GBM marker'
    }
    CLASS_LABELS = {
        0: {'en': 'LGG (Lower-Grade Glioma)', 'fa': 'LGG (گلیومای کم‌درجه)', 'severity': 'low'},
        1: {'en': 'GBM (Glioblastoma Multiforme)', 'fa': 'GBM (گلیوبلاستوما)', 'severity': 'high'}
    }

# ============================================
# Logging
# ============================================

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================
# Flask App
# ============================================

app = Flask(__name__)

# Load model artifacts
model = None
scaler = None
feature_names = None
metadata = None

def load_artifacts():
    global model, scaler, feature_names, metadata
    try:
        model = joblib.load(Config.MODEL_PATH)
        scaler = joblib.load(Config.SCALER_PATH)
        feature_names = joblib.load(Config.FEATURES_PATH)
        if os.path.exists('Models/model_metadata.pkl'):
            metadata = joblib.load('Models/model_metadata.pkl')
        logger.info("✅ All artifacts loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"❌ Error loading artifacts: {e}")
        return False

# ============================================
# Routes
# ============================================

@app.route('/')
def index():
    if model is None:
        return render_template('error.html', error="Model not loaded. Please run train_model.py first.")
    return render_template('index.html', 
                          genetic_features=Config.GENETIC_FEATURES,
                          gene_descriptions=Config.GENE_DESCRIPTIONS)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('result.html', error="Model not loaded.")
    
    try:
        form_data = request.form
        
        # Build patient data
        patient_data = {
            'Gender': int(form_data.get('Gender', 0)),
            'Age_at_diagnosis': float(form_data.get('Age_at_diagnosis', 50)),
            'Race': int(form_data.get('Race', 0))
        }
        
        # Genetic features
        for gene in Config.GENETIC_FEATURES:
            patient_data[gene] = 1 if form_data.get(gene) == 'on' else 0
        
        # Prepare DataFrame
        df = pd.DataFrame([patient_data])
        df = df[feature_names]
        
        # Scale and predict
        X_scaled = scaler.transform(df)
        prediction = model.predict(X_scaled)[0]
        probabilities = model.predict_proba(X_scaled)[0]
        
        # Calculate confidences
        confidence_lgg = float(probabilities[0]) * 100
        confidence_gbm = float(probabilities[1]) * 100
        confidence = confidence_gbm if prediction == 1 else confidence_lgg
        
        # Feature contributions
        feature_contributions = np.abs(X_scaled[0])
        top_indices = np.argsort(feature_contributions)[-5:][::-1]
        top_features = [(feature_names[i], round(float(feature_contributions[i]), 2)) for i in top_indices]
        
        # Mutated genes
        mutated_genes = [gene for gene in Config.GENETIC_FEATURES if patient_data[gene] == 1]
        
        # Scenario warning
        scenario_warning = len(mutated_genes) >= 15
        warning_message = f"سناریوی غیرواقعی: {len(mutated_genes)} ژن جهش‌یافته! در دنیای واقعی بیماران معمولاً ۲ تا ۶ جهش دارند." if scenario_warning else None
        
        # Build result
        result = {
            'predicted_class': int(prediction),
            'predicted_label': Config.CLASS_LABELS[prediction]['en'],
            'predicted_label_fa': Config.CLASS_LABELS[prediction]['fa'],
            'confidence': round(confidence, 1),
            'confidence_lgg': round(confidence_lgg, 1),
            'confidence_gbm': round(confidence_gbm, 1),
            'top_features': top_features,
            'mutated_genes': mutated_genes,
            'patient_age': patient_data['Age_at_diagnosis'],
            'patient_gender': 'Male / مرد' if patient_data['Gender'] == 0 else 'Female / زن',
            'scenario_warning': scenario_warning,
            'warning_message': warning_message,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        logger.info(f"Prediction: {result['predicted_label']} ({result['confidence']}%)")
        return render_template('result.html', result=result)
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return render_template('result.html', error=f"خطا در پیش‌بینی: {str(e)}")

@app.route('/api/predict', methods=['POST'])
def api_predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    try:
        data = request.get_json()
        df = pd.DataFrame([data])[feature_names]
        X_scaled = scaler.transform(df)
        prediction = model.predict(X_scaled)[0]
        probabilities = model.predict_proba(X_scaled)[0]
        return jsonify({
            'predicted_class': int(prediction),
            'predicted_label': Config.CLASS_LABELS[prediction]['en'],
            'confidence_lgg': round(float(probabilities[0]) * 100, 1),
            'confidence_gbm': round(float(probabilities[1]) * 100, 1)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy' if model else 'unhealthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.errorhandler(404)
def not_found(error):
    return render_template('error.html', error="Page not found / صفحه پیدا نشد"), 404

# ============================================
# Main
# ============================================

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
    
    if load_artifacts():
        print(f"✅ Model loaded successfully!")
        print(f"📊 Features: {len(feature_names)}")
    else:
        print("❌ Failed to load model. Please run: python train_model.py")
        exit(1)
    
    print(f"\n🌐 Open: http://{Config.HOST}:{Config.PORT}")
    print("=" * 60 + "\n")
    
    app.run(debug=True, host=Config.HOST, port=Config.PORT)