from sklearn.preprocessing import StandardScaler
import joblib


def scale_data(x_train, x_test):
    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled
