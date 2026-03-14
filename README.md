# Object Detection Project

โปรเจกต์ตรวจจับวัตถุด้วย YOLOv8

## โครงสร้างโปรเจกต์

```
Object_Detection_Project/
├── app.py                  # Web Application (Flask)
├── templates/
│   └── index.html         # หน้าเว็บ
├── models/
│   ├── best.pt            # โมเดลที่ train แล้ว
│   └── yolov8n.pt         # โมเดลต้นฉบับ
├── dataset/
│   ├── data.yaml          # ข้อมูล dataset
│   └── train/             # ข้อมูล training
├── scripts/
│   ├── train.py           # สคริปต์ train
│   └── evaluate.py        # สคริปต์ประเมินผล
├── uploads/               # รูปที่อัปโหลด
└── runs/                  # ผลลัพธ์การ train

```

## Classes (5 ประเภท)
- bag coin
- bag cosmetic
- bag magnet_glasses
- bag magnet_small
- bagglasses

## วิธีใช้งาน

### รัน Web Application
```bash
python app.py
```
เปิดเบราว์เซอร์: http://127.0.0.1:5000

### ฟีเจอร์
- 📤 Upload รูปภาพ
- 📷 เปิดกล้อง (Webcam)
- 🎯 แสดง Bounding Box + ชื่อวัตถุ + Confidence

## Requirements
```bash
pip install flask opencv-python pillow pillow-heif ultralytics
```
