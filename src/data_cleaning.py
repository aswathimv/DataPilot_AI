import pandas as pd

def analyze_missing_values(df):
    print("\n====== Missing Values Analysis ======\n")

    missing_count=df.isnull().sum()
    missing_per=(df.isnull().sum()/len(df)*100)

    missing_df=pd.DataFrame({'Missing Count':missing_count,'Missing Percentage':missing_per})
    missing_df=missing_df[missing_df['Missing Count']>0].sort_values(by='Missing Count',ascending=False)

    print("\n Missing values summary:\n",missing_df)

    if missing_df.empty:
        print("\n No missing values found in the dataset.")
    else:
        print("\n Columns with missing values:\n",missing_df.index.tolist())

    return missing_df

def remove_duplicates(df):
    print("\n====== Duplicate Rows Analysis ======\n")
    
    duplicate_count=df.duplicated().sum()
    print("\n Total duplicate rows:",duplicate_count)

    cleaned_df=df.drop_duplicates().copy()
    print("\n Duplicate rows removed. Cleaned dataset shape:", cleaned_df.shape,len(cleaned_df))

    return cleaned_df

def clean_dataset(df):

    print("\n====== Data Cleaning ======\n")

    original_shape=df.shape
    print("\n Original dataset shape:", original_shape)

    #Analyze and remove duplicates
    missing_df=analyze_missing_values(df)
    cleaned_df=remove_duplicates(df)

    print("\n ====== Data Cleaning Completed ======\n")

    print("Original dataset shape:", original_shape)
    print("\nCleaned dataset shape:", cleaned_df.shape)

    print("\nColumns with missing values:\n",missing_df.index.tolist())

    print("\nTotal duplicate rows removed:",original_shape[0]-cleaned_df.shape[0])
    print("\nCleaned dataset preview:\n",cleaned_df.head())

    print("\n Dataset cleaning completed successfully!")

    return cleaned_df
    
def recommend_missing_value_stratergy(df):

    print("\n======Missing value recommendations=======\n")

    recommendation={}

    missing_columns=df.columns[df.isnull().any()]

    for column in missing_columns:
        missing_percentage=df[column].isnull().mean()*100
        column_name=column.lower()

        identifier_keywords = (
    "id",
    "code",
    "number",
    "no"
    )

    is_identifier = (
    column_name.endswith(identifier_keywords)
    or column_name.startswith(identifier_keywords)
    )

    if is_identifier:
        stratergy="Leave unchanged" 
    elif missing_percentage>=50:
        stratergy="Investigate further."
    elif pd.api.types.is_numeric_dtype(df[column]):
        stratergy="Median"
    else:
        stratergy="Mode"

    recommendation[column]={
        "missing_percentage":round(missing_percentage, 2),
        "recommended_stratergy":stratergy
    }

    for column,details in recommendation.items():
        print(f"\nColumn: {column}")
        print(f"Missing Percentage: {details['missing_percentage']}%")
        print(f"Recommended Strategy: {details['recommended_stratergy']}")

    return recommendation

def handle_missing_values(df,user_choices, custom_values=None):

    print("\n =====Applying the missing value stratergies =====\n")

    cleaned_df=df.copy()
    if custom_values is None:
        custom_values = {}
    print("\n User choices for missing value handling:\n",user_choices)
    for column,stratergy in user_choices.items():
        if column not in cleaned_df.columns:
            print(f"\n Column '{column}' not found in the dataset. Skipping.")
            continue
        print(f"\n Column:{column}, Strategy: {stratergy}")
        
        if stratergy=="leave_unchanged":
            print("Missing values left unchanged.")
        elif stratergy == "investigate_further":

            print("Skipping column. Further investigation required.")
        
        elif stratergy == "mean":

            if pd.api.types.is_numeric_dtype(cleaned_df[column]):

                cleaned_df[column] = cleaned_df[column].fillna(
                    cleaned_df[column].mean()
                )

            else:
                print("Mean strategy requires a numerical column.")

        elif stratergy == "median":

            if pd.api.types.is_numeric_dtype(cleaned_df[column]):

                cleaned_df[column] = cleaned_df[column].fillna(
                    cleaned_df[column].median()
                )

            else:
                print("Median strategy requires a numerical column.")

        elif stratergy == "mode":

            mode_values = cleaned_df[column].mode()

            if not mode_values.empty:

                cleaned_df[column] = cleaned_df[column].fillna(
                    mode_values.iloc[0]
                )

        elif stratergy == "constant":

            if column in custom_values:

                cleaned_df[column] = cleaned_df[column].fillna(
                    custom_values[column]
                )

            else:
                print("No custom value provided. Skipping column.")

        elif stratergy == "drop_rows":

            cleaned_df = cleaned_df.dropna(subset=[column])

        else:
            print(f"Unsupported strategy: {stratergy}")

    print("\n========== CLEANING RESULT ==========")

    print("Original shape:", df.shape)
    print("Cleaned shape:", cleaned_df.shape)

    print("\nRemaining missing values:")
    print(cleaned_df.isnull().sum())

    return cleaned_df

def validate_dataset(df):
    print("\n======Data validation=======\n")

    validation_report={}

    #check for negativevalues in numerical columns

    numerical_cols=df.select_dtypes(include='number').columns

    for column in numerical_cols:
        print(f"\nChecking column: {column} for negative values.")
        negative_count = (df[column] < 0).sum()

        # if negative_count > 0:

        #     validation_report[column] = {
        #         "issue": "Negative values detected",
        #         "count": int(negative_count)
        #     }
        if negative_count > 0:

            validation_report[column] = {
                "issue": "Negative values detected",
                "count": int(negative_count),
                "recommended_action": "Investigate before modifying",
                "status": "Pending user review"
            }
    # Check columns containing only missing values
    empty_columns = df.columns[df.isnull().all()].tolist()

    for column in empty_columns:

        validation_report[column] = {
            "issue": "Entire column contains missing values",
            "count": len(df),
            "recommended_action": "Review before removing",
            "status": "Pending user review"
        }

    # Display validation report
    if validation_report:

        for column, details in validation_report.items():

            print("\nColumn:", column)
            print("Issue:", details["issue"])
            print("Count:", details["count"])
            print("Recommended action:", details["recommended_action"])
            print("Status:", details["status"])

    else:
        print("No validation issues detected.")

    return validation_report

def inspect_negative_values(df):

    print("\n========== NEGATIVE VALUE INSPECTION ==========")

    numerical_cols = df.select_dtypes(include="number").columns

    negative_report = {}

    for column in numerical_cols:

        negative_rows = df[df[column] < 0]

        if not negative_rows.empty:

            negative_count = len(negative_rows)

            negative_percentage = (
                negative_count / len(df)
            ) * 100
            column_name = column.lower()

            if "quantity" in column_name:
                recommendation = "Possible returns or cancellations. Review before modifying."

            elif any(word in column_name for word in ["price", "amount", "cost", "balance"]):
                recommendation = "Possible financial adjustment. Investigate before modifying."

            else:
                recommendation = "Negative values detected. Investigate based on dataset context."
            negative_report[column] = {
                "negative_count": int(negative_count),
                "negative_percentage": round(negative_percentage, 2),
                "sample_records": negative_rows.head(10).to_dict(
                    orient="records"
                ),
                "recommendation": recommendation,
                "status": "Pending user review"
            }

            print(f"\nColumn: {column}")
            print("Negative value count:", negative_count)
            print("Negative percentage:", round(negative_percentage, 2), "%")

    print("\n========== INSPECTION COMPLETED ==========")

    return negative_report

def generate_cleaning_summary(
    original_df,
    cleaned_df,
    duplicate_count,
    missing_before,
    missing_after,
    user_choices,
    negative_report
):

    cleaning_summary = {

        "original_shape": original_df.shape,

        "cleaned_shape": cleaned_df.shape,

        "duplicate_rows_removed": duplicate_count,

        "missing_values_before": missing_before,

        "missing_values_after": missing_after,

        "user_selected_strategies": user_choices,

        "negative_values_report": negative_report,

    }

    return cleaning_summary

if __name__=="__main__":

    from src.data_loader import load_dataset

    dataset_path = "data/raw/Online Retail.xlsx"

    # Step 1: Load original dataset
    df = load_dataset(dataset_path)
    missing_before = df.isnull().sum().to_dict()

    # Step 2: Remove duplicates
    deduplicated_df = remove_duplicates(df)
    duplicate_count = len(df) - len(deduplicated_df)

    # Step 3: Analyse missing values
    analyze_missing_values(deduplicated_df)

    # Step 4: Generate recommendations
    recommendations = recommend_missing_value_stratergy(
        deduplicated_df
    )

    # Step 5: User choices
    user_choices = {
        "CustomerID": "leave_unchanged",
        "Description": "constant"
    }

    custom_values = {
        "Description": "Unknown"
    }

    # Step 6: Apply user-selected strategies
    cleaned_df = handle_missing_values(
        deduplicated_df,
        user_choices,
        custom_values
    )
    missing_after = cleaned_df.isnull().sum().to_dict()

    # Step 7: Validate
    validation_report = validate_dataset(cleaned_df)

    # Step 8: Inspect negative values
    negative_report = inspect_negative_values(cleaned_df)

    print("\nNegative value report:")
    print(negative_report)

    # Step 9: Generate cleaning summary
    cleaning_summary = generate_cleaning_summary(
        df,
        cleaned_df,
        duplicate_count,
        missing_before,
        missing_after,
        user_choices,
        negative_report
    )

    print("\nCleaning summary:")
    print(cleaning_summary)