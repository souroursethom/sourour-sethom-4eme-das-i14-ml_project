
def handle_outliers(data):

    # Colonnes numériques continues à vérifier
    columns = [
        "CreditScore",
        "Age",
        "Balance",
        "EstimatedSalary"
    ]

    for column in columns:

        # Calcul du premier et troisième quartile
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)

        # Calcul de l'écart interquartile
        IQR = Q3 - Q1

        # Définir les limites
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Remplacer les valeurs aberrantes par les limites
        data[column] = data[column].clip(
            lower=lower_bound,
            upper=upper_bound
        )

    return data
