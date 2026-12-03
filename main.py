import argparse
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train and save the model")
    parser.add_argument(
        "--evaluate", action="store_true", help="Evaluate the saved model"
    )
    parser.add_argument("--predict", action="store_true", help="Predict on test data")
    parser.add_argument("--save", action="store_true", help="Train and save the model")
    parser.add_argument("--load", action="store_true", help="Load the saved model")
    args = parser.parse_args()

    if args.prepare:
        x_train, x_test, y_train, y_test = prepare_data()
        print("Data prepared.")
        print(f"Train: {x_train.shape} | Test: {x_test.shape}")

    if args.train or args.save:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    if args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    if args.predict:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        print("Predictions (10 premières):", predict(model, x_test)[:10])

    if args.load:
        model = load_model()
        print(model)


if __name__ == "__main__":
    main()
