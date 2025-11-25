from ultralytics import YOLO

def entrenar():
    model = YOLO('yolov8n-seg.pt')
    results = model.train(
        data='data.yaml',
        epochs=50,
        imgsz=640,
        batch=8,
        name='personas_perros_gatos',
        patience=20,
        save=True,
        pretrained=True,
        optimizer='AdamW',
        lrf=0.01,
        lr0=0.001,
        verbose=True,
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5
        )
    return model

modelo=entrenar()
