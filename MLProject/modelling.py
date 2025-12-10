import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
import dagshub
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# Konfigurasi DagsHub
DAGSHUB_REPO_OWNER = "RendieRYU"
DAGSHUB_REPO_NAME = "Telco-Churn-Experiment" 

# Setup Tracking URI otomatis ke DagsHub
if os.environ.get('GITHUB_ACTIONS') == 'true':
    print("Sedang jalan di GitHub Actions: Skip DagsHub Login & gunakan Local Tracking")
    # Set tracking ke folder lokal sementara agar tidak butuh internet/login
    mlflow.set_tracking_uri("file:./mlruns")
else:
    # Jika jalan di laptop lokal, baru login ke DagsHub
    dagshub.init(repo_owner=DAGSHUB_REPO_OWNER, repo_name=DAGSHUB_REPO_NAME, mlflow=True)
    mlflow.set_experiment("Telco Churn Experiment")

def load_data(folder_path):
    X_train = pd.read_csv(os.path.join(folder_path, 'X_train.csv'))
    X_test = pd.read_csv(os.path.join(folder_path, 'X_test.csv'))
    y_train = pd.read_csv(os.path.join(folder_path, 'y_train.csv')).values.ravel()
    y_test = pd.read_csv(os.path.join(folder_path, 'y_test.csv')).values.ravel()
    return X_train, X_test, y_train, y_test

def train_and_log():
    # 1. Load Data
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_data('TelcoCustomerChurn_preprocessing')

    # 2. Setup Hyperparameter Tuning (Skilled)
    # Kita pakai RandomForest
    rf = RandomForestClassifier(random_state=42)
    
    # Parameter yang akan di-tuning
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10],
        'min_samples_split': [2, 5]
    }

    print("Memulai Hyperparameter Tuning...")
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, verbose=1, n_jobs=-1)
    
    # Mulai MLflow Run
    with mlflow.start_run(run_name="RandomForest_Tuning_Advance"):
        
        # Latih Model
        grid_search.fit(X_train, y_train)
        
        # Ambil model terbaik
        best_model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        print(f"Model Terbaik: {best_params}")

        # Prediksi
        y_pred = best_model.predict(X_test)

        # Hitung Metriks
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # --- MANUAL LOGGING (Syarat Advance) ---
        # 1. Log Hyperparameters
        mlflow.log_params(best_params)
        
        # 2. Log Metrics
        mlflow.log_metrics({
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1
        })

        # 3. Log Model
        print("Menyimpan model secara manual...")
        model_filename = "model_rf_churn.joblib"
        joblib.dump(best_model, model_filename)
        
        # Upload file model ke DagsHub sebagai artifact
        mlflow.log_artifact(model_filename)
        print("Model berhasil di-upload sebagai artifact.")

        # --- ARTEFAK TAMBAHAN (Syarat Advance: Minimal 2) ---
        
        # Artefak 1: Confusion Matrix Image
        plt.figure(figsize=(6,5))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig("confusion_matrix.png")
        plt.close()
        
        mlflow.log_artifact("confusion_matrix.png") # Upload ke DagsHub
        print("Artefak 1 (Confusion Matrix) terupload.")

        # Artefak 2: Feature Importance Text File
        importances = best_model.feature_importances_
        feature_names = X_train.columns
        
        feature_imp_path = "feature_importance.txt"
        with open(feature_imp_path, "w") as f:
            f.write("Feature Importance Ranking:\n")
            # Urutkan dari yang terbesar
            sorted_idx = importances.argsort()[::-1]
            for i in sorted_idx:
                f.write(f"{feature_names[i]}: {importances[i]:.4f}\n")
        
        mlflow.log_artifact(feature_imp_path) # Upload ke DagsHub
        print("Artefak 2 (Feature Importance) terupload.")
        
        print(f"Selesai! Cek hasil di DagsHub: https://dagshub.com/{DAGSHUB_REPO_OWNER}/{DAGSHUB_REPO_NAME}")

if __name__ == "__main__":
    train_and_log()