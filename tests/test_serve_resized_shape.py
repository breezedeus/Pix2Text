import io
from unittest.mock import Mock

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from pix2text import serve


@pytest.fixture
def upload():
    data = io.BytesIO()
    Image.new("RGB", (24, 24), "white").save(data, format="PNG")
    return {"image": ("page.png", data.getvalue(), "image/png")}


@pytest.mark.parametrize("data, expected", [({}, 768), ({"resized_shape": "798"}, 798)])
def test_resized_shape_as_integer(monkeypatch, upload, data, expected):
    engine = Mock()
    engine.recognize.return_value = "ok"
    monkeypatch.setattr(serve, "P2T", engine, raising=False)
    with TestClient(serve.app) as client:
        response = client.post("/pix2text", files=upload, data=data)

    assert response.status_code == 200
    assert response.json()["results"] == "ok"
    engine.recognize.assert_called_once()
    assert engine.recognize.call_args.kwargs["resized_shape"] == expected


@pytest.mark.parametrize("value", ["abc", "0", "-1", "1"])
def test_invalid_resized_shape_is_rejected_before_ocr(monkeypatch, upload, value):
    engine = Mock()
    monkeypatch.setattr(serve, "P2T", engine, raising=False)
    with TestClient(serve.app, raise_server_exceptions=False) as client:
        response = client.post("/pix2text", files=upload, data={"resized_shape": value})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "resized_shape"]
    engine.recognize.assert_not_called()
