# -*- coding: utf-8 -*-
"""
Created on Wed Apr 23 17:59:37 2025

@author: Elif
"""

from ultralytics import YOLO
import cv2
import smtplib
from email.mime.text import MIMEText

# Mail işlemleri
def send_email(subject, body):
    sender_email = "ealtinbulak5@gmail.com"
    receiver_email = "ealtinbulak5@gmail.com"
    password = "hwzz gjex tbgv pweh"

    message = MIMEText(body)
    message["Subject"] = subject
    message["From"] = sender_email
    message["To"] = receiver_email

    try:
        server = smtplib.SMTP_SSL("smtp.gmail.com", 465)
        server.login(sender_email, password)
        server.sendmail(sender_email, receiver_email, message.as_string())
        server.quit()
        print("📬 Uyarı maili gönderildi!")
    except Exception as e:
        print("❌ Mail gönderilemedi:", e)

# Google Colab üzerinden eğitilen veri 
model = YOLO("best.pt")


cap = cv2.VideoCapture(1)
cap.set(3, 1280)
cap.set(4, 720)

print("'q' çıkışı")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kamera görüntüsü alınamadı.")
        break

    cv2.imwrite("temp.jpg", frame)
    results = model.predict(source="temp.jpg", conf=0.3)

    annotated = results[0].plot()
    cv2.imshow("Güvenlik Kamerası", annotated)

    names = results[0].names
    boxes = results[0].boxes.cls.tolist()
    detected = [names[int(i)].strip().lower() for i in boxes]

    print("🎯 Algılananlar:", detected)

    # AGENT KONTROL + MAIL
    if "person" in detected:
        if "helmet" not in detected or "vest" not in detected:
            print("🚨 UYARI: KASK veya YELEK eksik!")
            send_email(
                "🚨 GÜVENLİK UYARISI",
                "KASK veya YELEK eksik! Güvenlik ihlali tespit edildi.\nGönderen: Elif'in Ajanı 👩‍💻"
            )
        else:
            print("✅ Kişi ve ekipmanlar TAM.")
    else:
        print("📷 Kişi tespit edilemedi.")

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("🚪 Program kapatıldı.")


