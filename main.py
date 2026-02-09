from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import io
import base64
import random
from datetime import datetime

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="."), name="static")
model = YOLO('yolov8n.pt')

COLORS = {0: "#6366f1", 2: "#3b82f6", 3: "#10b981"} # Modern Renkler

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...), mode: str = Form(...)):
    start_time = datetime.now()
    
    # 1. Görüntü İşleme
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data))
    
    target_id = 0
    if mode == "car": target_id = 2
    elif mode == "motorcycle": target_id = 3

    # 2. AI Tahmini
    results = model(image, conf=0.30)
    
    count = 0
    draw = ImageDraw.Draw(image)
    
    try: font = ImageFont.truetype("arial.ttf", 20)
    except: font = ImageFont.load_default()

    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == target_id:
                count += 1
                x1, y1, x2, y2 = box.xyxy[0]
                color = COLORS.get(target_id, "#6366f1")
                
                # Cyberpunk Çerçeve (Köşeli)
                w = 4
                l = 15 # Köşe uzunluğu
                # Sol Üst
                draw.line([(x1, y1), (x1+l, y1)], fill=color, width=w)
                draw.line([(x1, y1), (x1, y1+l)], fill=color, width=w)
                # Sağ Alt
                draw.line([(x2, y2), (x2-l, y2)], fill=color, width=w)
                draw.line([(x2, y2), (x2, y2-l)], fill=color, width=w)
                # Tam Kutu (İnce)
                draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=1)

    # 3. Çıktı Hazırlama
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG", quality=90)
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    # Simüle Edilmiş Veriler
    process_time = (datetime.now() - start_time).total_seconds()
    capacity_fill = min(100, int((count / 50) * 100)) # 50 kişilik kapasite varsayımı

    return JSONResponse({
        "count": count,
        "process_time": round(process_time, 2),
        "capacity": capacity_fill,
        "annotated_image": f"data:image/jpeg;base64,{img_str}",
        "log": f"AI Analizi Tamamlandı. {count} nesne tespit edildi. İşlem süresi: {process_time}sn"
    })