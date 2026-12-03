
from sklearn.model_selection import train_test_split


def split_data(data):

    # X contient les caractéristiques utilisées pour prédire
    X = data.drop("Exited", axis=1)

    # y contient la variable cible
    y = data["Exited"]

    # Séparer les données : 80% train et 20% test
    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=1
    )

    return x_train, x_test, y_train, y_test
