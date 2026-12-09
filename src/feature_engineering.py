

def add_engineered_features(df):
    """
    Create selected engineered features from existing
    insurance claim fields.
    """

    df = df.copy()

    # Policy type and vehicle category interaction
    df["Policy_Vehicle_Combination"] = (
        df["PolicyType"].astype(str) + "_" +
        df["VehicleCategory"].astype(str)
    )

    return df