from ultralytics import YOLO

# Load the latest YOLO26n model (nano version for speed)
model = YOLO("yolo26n.pt")

results = model.predict(
    source="output_task3.mp4", 
    save=True,  
    show=True,  
    stream=True 
)

# Process results
for r in results:
    pass  