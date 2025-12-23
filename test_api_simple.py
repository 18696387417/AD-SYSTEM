import requests
import json

BASE_URL = "http://localhost:8000"

def test_models():
    try:
        resp = requests.get(f"{BASE_URL}/api/models")
        print(f"GET /models: {resp.status_code}")
        print(json.dumps(resp.json(), indent=2))
    except Exception as e:
        print(f"GET /models failed: {e}")

if __name__ == "__main__":
    test_models()
