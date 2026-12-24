from src.models.train import train_model
from src.models.evaluate import evaluate_model

def main() :
    model, X_test, y_test = train_model()
    results = evaluate_model(model, X_test, y_test)

    print("\n Model Evaluation Results")
    print(results)


if __name__ == "__main__":
    main()
