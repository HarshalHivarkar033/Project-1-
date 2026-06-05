from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import joblib
import os

app = Flask(__name__)

# ── Load model (train on first run if pkl doesn't exist) ──────────────────────
MODEL_PATH = 'heart_disease_model.pkl'

def train_and_save():
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression

    df = pd.read_csv('heart_disease_data.csv')
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(C=1.0, max_iter=1000, random_state=42))
    ])
    pipe.fit(X_train, y_train)
    joblib.dump(pipe, MODEL_PATH)
    print(f'Model trained and saved to {MODEL_PATH}')
    return pipe

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print('Model loaded from disk ✓')
else:
    print('No saved model found — training now...')
    model = train_and_save()

FEATURE_NAMES = ['age','sex','cp','trestbps','chol','fbs','restecg',
                 'thalach','exang','oldpeak','slope','ca','thal']

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        values = [float(data[f]) for f in FEATURE_NAMES]
        input_df = pd.DataFrame([values], columns=FEATURE_NAMES)

        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])

        return jsonify({
            'prediction': prediction,
            'probability': round(probability * 100, 1),
            'label': 'Heart Disease Detected' if prediction == 1 else 'No Heart Disease',
            'risk': 'High' if probability >= 0.7 else ('Medium' if probability >= 0.4 else 'Low'),
            'status': 'success'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/model-info')
def model_info():
    """Return model metrics for the dashboard."""
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import train_test_split, cross_val_score

    df = pd.read_csv('heart_disease_data.csv')
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, y_pred).tolist()

    return jsonify({
        'test_accuracy': round(accuracy_score(y_test, y_pred) * 100, 2),
        'auc': round(roc_auc_score(y_test, y_prob) * 100, 2),
        'cv_mean': round(cv_scores.mean() * 100, 2),
        'cv_std': round(cv_scores.std() * 100, 2),
        'dataset_size': len(df),
        'feature_count': len(FEATURE_NAMES),
        'confusion_matrix': cm,
        'positive_cases': int(y.sum()),
        'negative_cases': int((y == 0).sum()),
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
