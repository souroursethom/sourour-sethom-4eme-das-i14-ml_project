import pandas as pd

def load_data(data_path='Churn_Modelling.csv'):
    """
    Charger le dataset depuis un fichier CSV.
    """
    data = pd.read_csv(data_path)
    return data
