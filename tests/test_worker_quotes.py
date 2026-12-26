import json
from unittest.mock import Mock
from fastapi.testclient import TestClient

from tts_playground.deepwell_worker.app import create_worker_app
from tts_playground.deepwell_worker.image_describer import GemmaImageDescriber


def test_speaker_and_voice():
    replies = iter([{"speaker": "Helen"}, {"gender": "female"}])
    model = GemmaImageDescriber(engine_loader=Mock, generate_fn=lambda *args: json.dumps(next(replies)))
    with TestClient(create_worker_app(image_describer=model)) as client:
        response = client.post("/quotes/speakers", json={"passages": [
            {"text": "Helen said:"}, {"text": "Hello", "quote_id": 1}
        ]})
        assert response.json() == {"1": {"name": "Helen", "gender": "female"}}
        assert client.post("/jobs", json={"item_id": "x", "text": "Hi", "voice": "missing"}).status_code == 422
