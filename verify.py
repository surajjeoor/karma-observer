import numpy as np, torch
from ultralytics import YOLO, RTDETR

print("CUDA Available:", torch.cuda.is_available(),"|",torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No CUDA device found")


y=YOLO("yolo11l.pt")
r=RTDETR("rtdetr-l.pt")

y.predict("https://ultralytics.com/images/bus.jpg", device=0, verbose=False)
r.predict("https://ultralytics.com/images/bus.jpg", device=0, verbose=False)

print("YOLOv11l and RT-DETR models loaded successfully and predictions made on dummy input \n both models are working  on GPU")