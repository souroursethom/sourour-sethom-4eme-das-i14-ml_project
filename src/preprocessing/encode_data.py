
import pandas as pd


def encode_data(data):

    # Transformer Gender en valeurs numériques
    data["Gender"] = data["Gender"].map({
        "Female": 0,
        "Male": 1
    })

    # Transformer Geography avec One-Hot Encoding
    data = pd.get_dummies(
        data,
        columns=["Geography"],
        dtype=int
    )

    return data
