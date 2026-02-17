# -*- coding: utf-8 -*-
"""
Created on Wed Apr 23 17:57:51 2025

@author: Elif
"""



from ultralytics import YOLO
from roboflow import Roboflow
import os

from roboflow import Roboflow
rf = Roboflow(api_key="DVq4M7nQ3wEYaJUlHjT1")
project = rf.workspace("siabar").project("ppe-dataset-for-workplace-safety")
version = project.version(1)
dataset = version.download("yolov8")

# YOLOv8 modelini yükle ve eğit
model = YOLO("yolov8n.pt")
model.train(data=os.path.join(dataset.location, "data.yaml"), epochs=10)

# Eğitim tamamlandığında model "runs/detect/train/weights/best.pt" konumunda oluşur
print("Eğitim tamamlandı. Model kaydedildi: runs/detect/train/weights/best.pt")
