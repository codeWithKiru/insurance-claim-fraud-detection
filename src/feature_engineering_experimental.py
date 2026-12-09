
def normalize_manufacturer(df):
    """
    Normalize known manufacturer spelling inconsistencies.
    Does not modify the original dataframe.
    """

    df = df.copy()

    manufacturer_mapping = {
        "Accura": "Acura",
        "Mecedes": "Mercedes",
        "Nisson": "Nissan",
        "Porche": "Porsche"
    }

    df["Make"] = df["Make"].replace(manufacturer_mapping)

    return df
