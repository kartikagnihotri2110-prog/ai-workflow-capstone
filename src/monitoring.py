import logging
import time
from src.config import LOG_DIR, LOG_PATH

def get_logger():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("aavail_api")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.FileHandler(LOG_PATH)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger

def timed_prediction(fn, logger, country):
    start = time.perf_counter()
    result = fn()
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info("prediction country=%s latency_ms=%.3f", country, elapsed_ms)
    return result, elapsed_ms
