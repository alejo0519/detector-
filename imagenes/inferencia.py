from ultralytics import YOLO


model = YOLO('./runs/segment/personas_perros_gatos/weights/best.pt')
resultado = model('./golden-retriever.jpg', conf=0.25)

humanos = 0
perros = 0
gatos = 0

for box in resultado[0].boxes:
    clase = resultado[0].names[int(box.cls[0])]
    
    
    if clase == 'humano':
        humanos += 1
    elif clase == 'perro':
        perros += 1
    elif clase == 'gato':
        gatos += 1

print(f"Se encontró: {humanos} humanos, {perros} perros y {gatos} gatos")

resultado[0].show()