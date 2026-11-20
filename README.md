# WeSee IA — detecção de objetos (YOLO11 + FastAPI)

Serviço que o **Backend-atlas** chama para saber o que a câmera do app está vendo.
Modelo: `best.pt` (YOLO11n treinado por você, 640 px, 25 classes):
`Bike, Building, Car, Person, Stairs, Traffic sign, Electrical Pole, Road, Motorcycle, Dustbin, Dog, Manhole, Tree, Guard rail,
Pedestrian crosswalk, Truck, Bus, Bench, Traffic Cone, Fire hydrant, Traffic Barrel, Plant Pot, Electrical Box, Chair, Bicycle Rack`.
O app só reconhece essas classes (é o que o modelo aprendeu); para reconhecer mais coisas, treine/troque o `best.pt`.

## Como rodar
**Windows:** dê dois cliques em `iniciar_ia.bat` · **Linux/macOS:** `./iniciar_ia.sh`
(cria o ambiente virtual, instala as dependências — a 1ª vez baixa o PyTorch, ~2 GB — e sobe em `http://0.0.0.0:8000`).

Manual:
```
python -m venv .venv && .venv\Scripts\activate        # Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```
Teste: abra `http://localhost:8000/docs`, use `POST /detect` com uma foto, ou `curl -F "file=@foto.jpg" http://localhost:8000/detect`.

## Contrato (o que o Backend-atlas espera)
`POST /detect` (multipart, campo `file`) →
```json
{"image_width": 480, "image_height": 640,
 "detections": [{"class": "Person", "confidence": 0.91, "x": 120.0, "y": 40.0, "width": 80.0, "height": 210.0}]}
```
`x`,`y` = canto superior esquerdo, em pixels da imagem enviada. `GET /health` → `{"status":"ok",...}`.
Quem calcula esquerda/frente/direita, proximidade, prioridade e as frases em português é o **backend** (não esta IA).

## Variáveis (opcionais)
`WESEE_MODEL` (caminho do .pt, padrão `best.pt`) · `WESEE_CONF` (confiança mínima, 0.25) · `WESEE_IMGSZ` (640) · `WESEE_IOU` (0.5) · `WESEE_MAX_DET` (40).
O backend ainda filtra por `ATLAS_MIN_CONFIDENCE` (padrão 0.35). Se o backend roda em outro PC, aponte `ATLAS_AI_BASE_URL=http://IP-DA-IA:8000`.

## Testes
`pip install -r requirements-dev.txt && pytest` — testa o contrato HTTP com um YOLO falso (não precisa de GPU nem do `best.pt`).
A inferência real com o `best.pt` roda na sua máquina (aqui não havia PyTorch); a primeira foto de teste confirma tudo.

## Dicas de desempenho
Em CPU, cada quadro leva ~0,1–0,4 s com YOLO11n. O app envia 1 quadro a cada ~1,5 s. Com GPU NVIDIA, instale o PyTorch com CUDA (ultralytics usa sozinho).

## Rodando na nuvem (para o app funcionar fora do seu PC)
O backend do app está no Render, e ele chama a IA pelo endereço `ATLAS_AI_BASE_URL`. Se a IA ficar só no seu PC, o backend na nuvem **não a enxerga**
(o app mostra "A IA está indisponível agora"). Opções:
1. **Publicar a IA** (usa o `Dockerfile` desta pasta): no Render, *New → Web Service → este repositório → Runtime: Docker*. O PyTorch + YOLO precisa de **~1 GB de RAM**
   (o plano gratuito de 512 MB provavelmente não aguenta; use um plano com mais memória). Depois, no serviço do **backend** defina a variável
   `ATLAS_AI_BASE_URL` = endereço público da IA (ex.: `https://wesee-ia.onrender.com`) e reinicie o backend.
2. **Deixar a IA no seu PC** e expô-la com um túnel (ex.: `cloudflared tunnel --url http://localhost:8000` ou ngrok) e usar o endereço do túnel em `ATLAS_AI_BASE_URL`.
Confira: `https://ENDERECO-DA-IA/health` deve responder `{"status":"ok",...}`. (O Dockerfile não foi testado aqui — valide o primeiro deploy.)
