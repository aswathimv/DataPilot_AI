import pandas as pd
from sklearn.ensemble import IsolationForest

def detect_outliers_iqr(df):

    print("\n====== Outlier detection (IQR) ======\n")

    numerical_cols=df.select_dtypes(include="number").columns

    outlier_report={}

    for column in numerical_cols:

        #Calculating Q1 and Q3
        Q1=df[column].quantile(0.25)
        Q3=df[column].quantile(0.75)
        IQR=Q3-Q1

        #Defining lower and upper bounds

        lower_bound=Q1-1.5*IQR
        upper_bound=Q3+1.5*IQR

        #Identifying outliers

        outliers=df[(df[column]<lower_bound)|(df[column]>upper_bound)]
        outlier_count=len(outliers)
        if outlier_count > 0:

            outlier_percentage = (
                outlier_count / len(df)
            ) * 100

            outlier_report[column] = {
                "Q1": float(Q1),
                "Q3": float(Q3),
                "IQR": float(IQR),
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound),
                "outlier_count": int(outlier_count),
                "outlier_percentage": round(outlier_percentage, 2),
                "sample_outliers": outliers[column].head(10).tolist(),
                "sample_records": outliers.head(10).to_dict(orient="records"),
                "recommendation": "Review outliers before modifying",
                "status": "Pending user review",
                "outlier_indices": outliers.index.tolist(),
            }

            print(f"\nColumn: {column}")
            print("Outlier count:", outlier_count)
            print("Outlier percentage:", round(outlier_percentage, 2), "%")
            print("Lower boundary:", lower_bound)
            print("Upper boundary:", upper_bound)

    print("\n========== IQR DETECTION COMPLETED ==========")

    return outlier_report

def detect_outlier_zscore(df,threshold=3):

    print("\n====== Outlier detection (Z-score) ======\n")

    numerical_cols=df.select_dtypes(include="number").columns

    outlier_report={}

    for column in numerical_cols:
        mean_value=df[column].mean()
        std_value=df[column].std()
        if std_value==0 or pd.isna(std_value):
            print(f"\nColumn: {column} has zero or NaN standard deviation. Skipping Z-score outlier detection.")
            continue
        z_scores=(df[column]-mean_value)/std_value

        #Identifying outliers

        outliers_mask=z_scores.abs()>threshold
        outliers=df[outliers_mask]
        outlier_count=len(outliers)
        if outlier_count > 0:
            outlier_percentage = (
                outlier_count / len(df)
            ) * 100

            outlier_report[column] = {
                "mean": float(mean_value),
                "std_dev": float(std_value),
                "threshold": threshold,
                "outlier_count": int(outlier_count),
                "outlier_percentage": round(outlier_percentage, 2),
                "sample_outliers": outliers[column].head(10).tolist(),
                "sample_records": outliers.head(10).to_dict(orient="records"),
                "recommendation": "Review outliers before modifying",
                "status": "Pending user review",
                "outlier_indices": outliers.index.tolist(),
            }

            print(f"\nColumn: {column}")
            print("Outlier count:", outlier_count)
            print("Outlier percentage:", round(outlier_percentage, 2), "%")
            print("Mean:", mean_value)
            print("Standard Deviation:", std_value)
    print("\n========== Z-SCORE DETECTION COMPLETED ==========")

    return outlier_report


def detect_outliers_isolation_forest(df,column_roles,contamination="auto",random_state=42):

    print("\n========== ISOLATION FOREST OUTLIER DETECTION ==========")

    # Step 1: Select columns identified as numerical
    feature_cols = [
        column
        for column, details in column_roles.items()
        if details["suggested_role"] == "Numerical"
        and column in df.columns
    ]

    # Step 2: Identify columns suggested as identifiers
    identifier_cols = [
        column
        for column, details in column_roles.items()
        if details["suggested_role"] == "Possible Identifier"
        and column in df.columns
    ]

    # Step 3: Select numerical features
    feature_df = df[feature_cols].copy()

    # Step 3: Remove columns that contain only missing values
    feature_df = feature_df.dropna(axis=1, how="all")

    # Update selected feature names
    feature_cols = feature_df.columns.tolist()

    if not feature_cols:
        print("No suitable numerical features available.")
        return {}

    # Step 4: Fill missing values using median
    feature_df = feature_df.fillna(feature_df.median())

    # Step 5: Remove constant columns
    feature_df = feature_df.loc[
        :, feature_df.nunique() > 1
    ]

    if feature_df.empty or feature_df.shape[1] == 0:
        print("No useful numerical features available.")
        return {}

    feature_cols = feature_df.columns.tolist()

    # Step 6: Create Isolation Forest model
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state
    )

    # Step 7: Predict anomalies
    predictions = model.fit_predict(feature_df)

    # -1 represents anomaly
    #  1 represents normal observation
    anomaly_mask = predictions == -1

    outlier_rows = df.loc[anomaly_mask]

    outlier_count = len(outlier_rows)
    outlier_percentage = (
        outlier_count / len(df)
    ) * 100 if len(df) > 0 else 0

    # Step 8: Generate report
    outlier_report = {
        "algorithm": "Isolation Forest",
        "features_used": feature_cols,
        "excluded_identifier_columns": identifier_cols,
        "contamination": contamination,
        "outlier_count": int(outlier_count),
        "outlier_percentage": float(round(outlier_percentage, 2)),
        "sample_records": outlier_rows.head(10).to_dict(
            orient="records"
        ),
        "recommendation": "Review detected anomalies before modifying",
        "status": "Pending user review",
        "outlier_indices": outlier_rows.index.tolist()
    }

    print("Features used:", feature_cols)
    print("Excluded identifier columns:", identifier_cols)
    print("Outlier count:", outlier_count)
    print("Outlier percentage:", round(outlier_percentage, 2), "%")

    print("\nSample anomalous records:")
    print(outlier_rows.head(10))

    print("\nIsolation Forest detection completed.")

    return outlier_report

#Compare the outlier indices from all three methods and generate a comparison report

def generate_outlier_comparison(
    df,
    iqr_report,
    zscore_report,
    isolation_forest_report
):
    print("\n========== OUTLIER COMPARISON REPORT ==========")

    # Step 1: Collect IQR outlier indices
    iqr_indices = set()

    for column_report in iqr_report.values():
        iqr_indices.update(column_report["outlier_indices"])

    # Step 2: Collect Z-score outlier indices
    zscore_indices = set()

    for column_report in zscore_report.values():
        zscore_indices.update(column_report["outlier_indices"])

    # Step 3: Collect Isolation Forest outlier indices
    isolation_indices = set(
        isolation_forest_report.get("outlier_indices", [])
    )

    # Step 4: Create comparison DataFrame
    comparison_df = pd.DataFrame(index=df.index)

    comparison_df["IQR"] = comparison_df.index.isin(iqr_indices)
    comparison_df["Z-Score"] = comparison_df.index.isin(zscore_indices)
    comparison_df["Isolation Forest"] = comparison_df.index.isin(
        isolation_indices
    )

    # Step 5: Count how many methods flagged each row
    comparison_df["methods_flagged"] = comparison_df[
        ["IQR", "Z-Score", "Isolation Forest"]
    ].sum(axis=1)

    # Step 6: Assign review priority
    comparison_df["review_priority"] = comparison_df[
        "methods_flagged"
    ].map({
        3: "High priority",
        2: "Review recommended",
        1: "Possible anomaly",
        0: "No anomaly detected"
    })

    # Step 7: Calculate summary statistics
    total_rows = len(df)

    unique_flagged_rows = (
        comparison_df["methods_flagged"] > 0
    ).sum()

    flagged_by_one = (
        comparison_df["methods_flagged"] == 1
    ).sum()

    flagged_by_two = (
        comparison_df["methods_flagged"] == 2
    ).sum()

    flagged_by_three = (
        comparison_df["methods_flagged"] == 3
    ).sum()

    not_flagged = (
        comparison_df["methods_flagged"] == 0
    ).sum()

    # Step 8: Generate comparison summary
    comparison_summary = {
        "total_rows": int(total_rows),
        "unique_flagged_rows": int(unique_flagged_rows),
        "flagged_by_one_method": int(flagged_by_one),
        "flagged_by_two_methods": int(flagged_by_two),
        "flagged_by_all_three_methods": int(flagged_by_three),
        "not_flagged": int(not_flagged),
        "flagged_percentage": float(
        round((unique_flagged_rows / total_rows) * 100, 2)
        ) if total_rows > 0 else 0.0
    }

    # Step 9: Display summary
    print("\n========== COMPARISON SUMMARY ==========")

    for key, value in comparison_summary.items():
        print(f"{key}: {value}")

    # Step 10: Identify records flagged by all three methods

    all_three_methods = comparison_df[
        comparison_df["methods_flagged"] == 3
    ]

    all_three_outliers = df.loc[all_three_methods.index]

    print("\n========== OUTLIERS FLAGGED BY ALL THREE METHODS ==========")

    print("Total records:", len(all_three_outliers))

    print("\nSample records:")
    
    # Display only columns available in the current dataset
    display_columns = [
        column for column in df.columns
        if column in all_three_outliers.columns
    ]

    print(
        all_three_outliers[display_columns]
        .head(10)
        .to_string()
    )
    return {
    "summary": comparison_summary,
    "comparison_details": comparison_df,
    "flagged_records": df.loc[
        comparison_df["methods_flagged"] > 0
    ].join(
        comparison_df[
            ["IQR", "Z-Score", "Isolation Forest",
             "methods_flagged", "review_priority"]
        ]
    ),
    "all_three_outliers": all_three_outliers
    }


if __name__ == "__main__":

    from src.data_loader import load_dataset
    from src.data_cleaning import (
        remove_duplicates,
        handle_missing_values
    )
    from src.data_inspection import identify_column_roles

    dataset_path = "data/raw/Online Retail.xlsx"
    # Step 1: Load original dataset
    df = load_dataset(dataset_path)

    # Step 2: Remove duplicates
    deduplicated_df = remove_duplicates(df)

    # Step 3: Handle missing values
    user_choices = {
        "CustomerID": "leave_unchanged",
        "Description": "constant"
    }

    custom_values = {
        "Description": "Unknown"
    }

    # Step 4: Create cleaned dataset
    cleaned_df = handle_missing_values(
        deduplicated_df,
        user_choices,
        custom_values
    )

    print("First 10 index values:")
    print(cleaned_df.index[:10].tolist())

    print("\nLast 10 index values:")
    print(cleaned_df.index[-10:].tolist())

    print("\nDataFrame shape:")
    print(cleaned_df.shape)
    
    # Step 5: Identify column roles
    column_roles = identify_column_roles(cleaned_df)

    print("\nColumn Role Report:")
    print(column_roles)

    # IQR detection
    iqr_report = detect_outliers_iqr(cleaned_df)

    # Z-score detection
    zscore_report = detect_outlier_zscore(cleaned_df)

    # Isolation Forest detection
    isolation_forest_report = detect_outliers_isolation_forest(cleaned_df,column_roles)

    comparison_report = generate_outlier_comparison(
    cleaned_df,
    iqr_report,
    zscore_report,
    isolation_forest_report
    )

    # Records flagged by outlier detection
    flagged_records = comparison_report["flagged_records"]

    # Records flagged by all three methods
    all_three_outliers = comparison_report["all_three_outliers"]

    print("\n========== FINAL OUTLIER COMPARISON ==========")

    print("\nComparison Summary:")
    print(comparison_report["summary"])

    print("\nComparison Details:")
    print(comparison_report["comparison_details"].head(10))

    print("\nFlagged Records:")
    print(flagged_records.head(10))

    print("\nRecords flagged by all three methods:")
    print(all_three_outliers.head(10))