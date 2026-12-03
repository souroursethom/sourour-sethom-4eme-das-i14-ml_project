def clean_data(data):
    # Supprimer les colonnes inutiles
    data = data.drop(
        ["RowNumber", "CustomerId", "Surname"],
        axis=1
    )

    # Supprimer les valeurs manquantes
    data = data.dropna()

    # Supprimer les doublons
    data = data.drop_duplicates()

    return data
