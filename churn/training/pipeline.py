from churn.config import train_data, valid_data
from churn.registry.promote import promote_model
from churn.registry.register import model_registry
from churn.training.compare_models import compare_models
from churn.training.feature_engineering import feature_engineering
from churn.training.load_data import load_data
from churn.training.preprocessing import preprocessing
from churn.training.save_artifacts import save_artifacts
from churn.training.train import train_models
from churn.training.validate_data import validate_data


def main(auto_promote: bool = False):
    print("="*60)
    print("CUSTOMER CHURN RETRAINING PIPELINE")
    print("="*60)

    print("\nLoading datasets...")
    loaded = load_data(train_data, valid_data)
    print(f"Dataset Shape: {loaded["train_data"].shape}")

    print("\nValidating data...")
    train_clean = validate_data(loaded["train_data"], "train_data")
    valid_clean = validate_data(loaded["valid_data"], "valid_data", for_training=False)
    print("Validating completed.")

    print("\nFeature Engineering...")
    train_encoded = feature_engineering(train_clean)
    valid_encoded  = feature_engineering(valid_clean)
    print(f"Total Features: {len(train_encoded.columns)}")

    print("\nPreprocessing...")
    preprocessed_train = preprocessing(train_encoded)
    print("Preprocessing completed.")

    print("\nTraining models...")
    training_results = train_models(preprocessed_train)
    print("Training completed.")

    best_metrics = training_results["results_df"].loc[training_results["best_model_name"]].to_dict()

    print("\nComparing with production model...")
    compare_result = compare_models(training_results, valid_encoded, preprocessed_train["X_test"], preprocessed_train["y_test"])
    print("Comparing completed.")

    if compare_result["deploy"]:
        approved = auto_promote
        if not approved:
            print("\nDeploy new training model? (y/N)")
            approved = input().strip().lower() == "y"
        if approved:
            print("\nRegistering model...")
            model_version = model_registry(training_results["best_model_uri"], best_metrics)
            print("Register model completed.")

            print("\nSaving new production artifacts...")
            save_artifacts(training_results["best_model"], preprocessed_train["scaler"], preprocessed_train["feature_names"], preprocessed_train["X_train"], training_results["best_model_name"], best_metrics, model_version, training_results["best_model_run_id"], training_results["best_y_prob"])
            print("Saving completed.")

            print("\nPromoting model...")
            promote_model(model_version)
            print("Promoted model.")
        else:
            print("Current model retained.")
    else:
        print("\nNew model not deployed.")

    print("="*60)
    print("CUSTOMER CHURN RETRAINING PIPELINE COMPLETED")
    print("="*60)

    print(f"Best Retrained Model : {training_results['best_model_name']}")

    if compare_result["reason"]:
        print(f"Reason: {compare_result['reason']}")

if __name__ == "__main__":
    import argparse
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--auto-promote", action="store_true")

    main(auto_promote=parser.parse_args().auto_promote)
