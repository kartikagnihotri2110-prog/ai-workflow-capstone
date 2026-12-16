from src.config import DATA_PATH, MODEL_PATH, METRICS_PATH
from src.model import train_and_save
if __name__ == "__main__":
    print(train_and_save(DATA_PATH, MODEL_PATH, METRICS_PATH))
