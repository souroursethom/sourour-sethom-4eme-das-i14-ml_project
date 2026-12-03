from src.preprocessing.load_data import load_data
from src.preprocessing.clean_data import clean_data
from src.preprocessing.encode_data import encode_data
from src.preprocessing.outliers import handle_outliers
from src.preprocessing.split_data import split_data
from src.preprocessing.scale_data import scale_data


def prepare_data(data_path="Churn_Modelling.csv"):
    # 1. Charger les données
    data = load_data(data_path)

    # 2. Nettoyer les données
    data = clean_data(data)

    # 3. Traiter les valeurs aberrantes
    data = handle_outliers(data)

    # 4. Encoder les variables catégorielles
    data = encode_data(data)

    # 5. Séparer les données en train et test
    x_train, x_test, y_train, y_test = split_data(data)

    # 6. Normaliser les données
    x_train, x_test = scale_data(x_train, x_test)

    return x_train, x_test, y_train, y_test
