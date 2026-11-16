"""Service configuration."""
import os

GATEWAY_URL = os.environ.get("GATEWAY_URL", "https://gateway.internal")
GATEWAY_TIMEOUT_SECONDS = float(os.environ.get("GATEWAY_TIMEOUT_SECONDS", "2.0"))
CAPTURE_MAX_RETRIES = int(os.environ.get("CAPTURE_MAX_RETRIES", "3"))
