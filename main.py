import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

try:
    # Step 1: Load CSV
    df = pd.read_csv("traffic.csv")
    print("✅ Dataset Loaded Successfully\n")
    print(df.head())

    # Step 2: Features (X) and Target (y)
    if all(col in df.columns for col in ["hour", "day", "temp", "rain", "traffic_volume"]):
        X = df[["hour", "day", "temp", "rain"]]   # Inputs
        y = df["traffic_volume"]                  # Target

        # Step 3: Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Step 4: Train model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Step 5: Predict
        y_pred = model.predict(X_test[:5])
        print("\n🔮 Sample Predictions:", y_pred)

        # Step 6: Error check
        mae = mean_absolute_error(y_test, model.predict(X_test))
        print("\n📊 Mean Absolute Error:", mae)
    else:
        print("❌ The required columns are not in the CSV. Required columns: hour, day, temp, rain, traffic_volume.")

except FileNotFoundError:
    print("❌ traffic.csv file not found.")
except Exception as e:
    print("❌ Error:", e)