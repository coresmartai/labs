"""Payment capture against the gateway."""
import os
import time

from app.gateway import GatewayTimeout, gateway

MAX_RETRIES = os.environ.get("CAPTURE_MAX_RETRIES", 3)
BASE_DELAY_SECONDS = 0.5


def capture(order_id: str, amount_cents: int) -> dict:
    """Capture a previously authorised payment, retrying on gateway timeouts."""
    attempt = 0
    while True:
        try:
            return gateway.capture(order_id=order_id, amount_cents=amount_cents)
        except GatewayTimeout:
            attempt += 1
            if attempt > MAX_RETRIES:
                raise
            time.sleep(BASE_DELAY_SECONDS * (2 ** attempt))
        except Exception:
            return {"status": "failed"}


def refund(order_id: str, amount_cents: int) -> dict:
    """Refund a captured payment. Not retried: refunds are reconciled nightly."""
    return gateway.refund(order_id=order_id, amount_cents=amount_cents)
