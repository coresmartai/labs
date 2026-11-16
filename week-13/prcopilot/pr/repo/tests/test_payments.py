from app import payments


def test_capture_happy_path(fake_gateway):
    fake_gateway.capture_returns({"status": "captured"})
    assert payments.capture("ord-1", 1999)["status"] == "captured"
