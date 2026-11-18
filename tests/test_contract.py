"""Testa o contrato HTTP com um YOLO falso (não precisa de torch nem do best.pt)."""
import io
import os
import sys

from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as service  # noqa: E402

client = TestClient(service.app)


class _Tensor:
    def __init__(self, v): self.v = v
    def tolist(self): return self.v
    def __getitem__(self, i): return self.v[i]
    def __float__(self): return float(self.v)
    def __int__(self): return int(self.v)


class _Box:
    def __init__(self, cls, conf, xyxy): self.cls, self.conf, self.xyxy = [cls], [conf], [_Tensor(xyxy)]


class _Result:
    names = {0: "Bike", 3: "Person", 4: "Stairs"}
    boxes = [_Box(4, 0.55, [10, 20, 110, 220]), _Box(3, 0.91, [300.4, 40.2, 380.4, 250.2])]


def _jpeg(w=640, h=480):
    buf = io.BytesIO(); Image.new("RGB", (w, h), (120, 120, 120)).save(buf, "JPEG"); return buf.getvalue()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_detect_devolve_o_contrato_esperado_pelo_backend(monkeypatch):
    monkeypatch.setattr(service, "run_inference", lambda image: _Result())
    r = client.post("/detect", files={"file": ("frame.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["image_width"] == 640 and body["image_height"] == 480
    dets = body["detections"]
    assert [d["class"] for d in dets] == ["Person", "Stairs"]          # ordenado por confiança
    p = dets[0]
    assert set(p) == {"class", "confidence", "x", "y", "width", "height"}
    assert (p["x"], p["y"], p["width"], p["height"]) == (300.4, 40.2, 80.0, 210.0)   # x/y = canto superior esquerdo


def test_sem_deteccoes_devolve_lista_vazia(monkeypatch):
    class Vazio: names = {}; boxes = []
    monkeypatch.setattr(service, "run_inference", lambda image: Vazio())
    r = client.post("/detect", files={"file": ("frame.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200 and r.json()["detections"] == []


def test_arquivo_invalido_e_400():
    r = client.post("/detect", files={"file": ("x.jpg", b"isto nao e imagem", "image/jpeg")})
    assert r.status_code == 400


def test_arquivo_vazio_e_400():
    r = client.post("/detect", files={"file": ("x.jpg", b"", "image/jpeg")})
    assert r.status_code == 400
