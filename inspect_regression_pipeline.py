from src.ml_model_saver import load_model_by_dataset_id

regression_model = load_model_by_dataset_id(
    "cancer_regression_test_001"
)

pipeline = regression_model["pipeline"]

print("\n========== PIPELINE STEPS ==========")
print(pipeline.named_steps.keys())

preprocessor = pipeline.named_steps["preprocessor"]

print("\n========== TRANSFORMERS ==========")
print(preprocessor.transformers_)

print("\n========== FITTED TRANSFORMERS ==========")
print(preprocessor.named_transformers_.keys())

for name, transformer in preprocessor.named_transformers_.items():
    print(f"\nTransformer: {name}")
    print(transformer)