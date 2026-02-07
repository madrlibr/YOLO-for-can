from ultralytics import YOLO

model = YOLO("model/best.pt")

result = model.predict(
    show=False,
    save=True,
    source="videoTest/testVideo2.mp4",
    imgsz=640,
    project="result",
    name=""
)

#the accuracy is still terrible, i assume that's because of the dataset