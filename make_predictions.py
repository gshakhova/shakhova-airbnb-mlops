import os
import pickle
from pathlib import Path

def load_env_file(path=".env"):

    env_path = Path(path)

    if not env_path.exists():

        return

    for line in env_path.read_text().splitlines():

        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:

            continue
        
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

load_env_file()

from train import (LOCAL_PATH, S3_BUCKET, S3_KEY, TEST_DATE, VAL_DATE,  
                   build_pipeline, read_data, split_by_snapshot)

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
OUTPUT_DIR = Path(os.getenv("PREDICTIONS_DIR", "predictions"))

def get_model(splits):

    """Загрузим сохраненный Pipeline или обучить его на train."""

    if MODEL_PATH.exists():

        print(f"Загружаем модель из {MODEL_PATH}")
        
        with MODEL_PATH.open("rb") as f:

            return pickle.load(f)

    print(f"Файл {MODEL_PATH} не найден, обучаем Pipeline на train")
    
    X_train, y_train = splits["train"]

    return build_pipeline(max_depth=7).fit(X_train, y_train)

def main():

    airbnb_df = read_data(S3_BUCKET, S3_KEY, LOCAL_PATH)
    splits = split_by_snapshot(airbnb_df)
    model = get_model(splits)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, file_name, date in [("val", "baseline_val.csv", VAL_DATE),
                                        ("test", "new_test.csv", TEST_DATE)]:
        X, y = splits[split_name]

        frame = X.copy()
    
        if "listing_id" in airbnb_df.columns:

            frame.insert(0, "listing_id", airbnb_df.loc[X.index, "listing_id"])
        
        frame["price"] = y
        frame["prediction"] = model.predict(X).round(2)

        path = OUTPUT_DIR / file_name
        frame.to_csv(path, index=False)

        print(f"{path}: {len(frame)} строк, снимок {date}, "
              f"Средний прогноз {frame['prediction'].mean():.2f}")

if __name__ == "__main__":

    main()
