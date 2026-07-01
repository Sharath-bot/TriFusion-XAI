import os
import joblib
import pandas as pd

# ----------------------------
# CHANGE ONLY THIS IF REQUIRED
# ----------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = {
    "Clinical":
        os.path.join(PROJECT_ROOT,
                     "models",
                     "xgboost",
                     "clinical",
                     "xgboost_80-20.joblib"),

    "Laboratory":
        os.path.join(PROJECT_ROOT,
                     "models",
                     "xgboost",
                     "laboratory",
                     "xgboost_80-20.joblib"),

    "Lifestyle":
        os.path.join(PROJECT_ROOT,
                     "models",
                     "xgboost",
                     "lifestyle",
                     "xgboost_80-20.joblib")
}

STREAMLIT_FEATURES = {

    "Clinical":[
        "RIDAGEYR",
        "RIAGENDR",
        "BMXBMI",
        "BMXWAIST",
        "BPXOSY1",
        "BPXODI1"
    ],

    "Laboratory":[
        "LBXGH",
        "LBXGLU",
        "LBDHDD",
        "LBXTC",
        "LBXTR"
    ],

    "Lifestyle":[
        "SMQ020",
        "ALQ100",
        "PAQ605",
        "SLD010",
        "DBQ700"
    ]
}

for modality, path in MODELS.items():

    print("="*70)
    print(modality.upper())
    print("="*70)

    model = joblib.load(path)

    df = pd.DataFrame({
        "Feature": model.feature_names_in_,
        "Importance": model.feature_importances_
    })

    df = df.sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    df["Collected_in_Streamlit"] = df["Feature"].isin(
        STREAMLIT_FEATURES[modality]
    )

    print("\nTop 20 Features\n")
    print(df.head(20))

    top20 = df.head(20)

    covered = top20["Collected_in_Streamlit"].sum()

    print("\nCoverage of Top20 Features")

    print(f"{covered}/20")

    print(f"{covered/20*100:.1f}%")

    print("\nMissing Important Features\n")

    print(
        top20[
            top20["Collected_in_Streamlit"]==False
        ][["Feature","Importance"]]
    )

    print("\n")