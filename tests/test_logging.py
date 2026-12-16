import logging
from src.monitoring import timed_prediction

def test_prediction_logging(caplog):
    logger = logging.getLogger("test_monitoring_logger")
    logger.setLevel(logging.INFO)
    with caplog.at_level(logging.INFO, logger="test_monitoring_logger"):
        value, latency = timed_prediction(lambda: 42, logger, "India")
    assert value == 42
    assert latency >= 0
    assert "prediction country=India" in caplog.text
