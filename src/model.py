import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 1. Entraîner le modèle
def train_model(x_train, y_train):
    """
    Entraîner un RandomForest avec 100 arbres.
    """
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)

    return model


# 2. Évaluer le modèle
def evaluate_model(model, x_test, y_test):
    """
    Calculer l'accuracy, la matrice de confusion et le rapport de classification.
    """
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    return accuracy


# 3. Sauvegarder le modèle
def save_model(model, model_path='model.joblib'):
    """
    Sauvegarder le modèle entraîné avec joblib.
    """
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


# 4. Charger le modèle
def load_model(model_path='model.joblib'):
    """
    Charger un modèle sauvegardé.
    """
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")

    return model


# 5. Prédire
def predict(model, features):
    """
    Retourner les prédictions du modèle.
    """
    return model.predict(features)
