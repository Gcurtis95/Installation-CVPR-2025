import pandas as pd
import joblib
import sklearn
from sklearn.ensemble import RandomForestRegressor

def train_and_save_model(filename, output_col, output_id):
    df = pd.read_csv(filename, skiprows=10, header=None,
                     names=["ID", "Time", "TrainingRound", "inputs1", "inputs2", output_col])
    df = df.dropna()
    X = df[["inputs1", "inputs2"]].astype(float)
    y = df[output_col].astype(float)

    model = RandomForestRegressor(n_estimators=100)
    model.fit(X, y)

    joblib.dump(model, f"model_output{output_id}.pkl")
    print(f"✅ Saved model_output{output_id}.pkl")

# Example (repeat for all 7 outputs)
train_and_save_model("Output1.txt", "output1", 1)