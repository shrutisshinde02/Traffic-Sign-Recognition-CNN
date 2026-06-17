import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load saved model
model = load_model("model/traffic_sign_model.h5")

# Map class numbers to labels
classes = {0: "Speed limit 20 km/h", 1: "Speed limit 30 km/h", 2: "Speed limit 50 km/h",
           3: "Speed limit 60 km/h", 4: "Speed limit 70 km/h", 5: "Speed limit 80 km/h",
           6: "End of speed limit 80 km/h", 7: "Speed limit 100 km/h", 8: "Speed limit 120 km/h",
           9: "No passing", 10: "No passing for vehicles over 3.5 tons",
           11: "Right-of-way at intersection", 12: "Priority road", 13: "Yield",
           14: "Stop", 15: "No vehicles", 16: "Vehicles over 3.5 tons prohibited",
           17: "No entry", 18: "General caution", 19: "Dangerous curve left",
           20: "Dangerous curve right", 21: "Double curve", 22: "Bumpy road",
           23: "Slippery road", 24: "Road narrows", 25: "Construction",
           26: "Traffic signal", 27: "Pedestrian crossing", 28: "School crossing",
           29: "Cycles crossing", 30: "Snow / Ice", 31: "Animals", 32: "Restriction ends",
           33: "Turn right", 34: "Turn left", 35: "Ahead only", 36: "Go straight or right",
           37: "Go straight or left", 38: "Keep right", 39: "Keep left",
           40: "Roundabout", 41: "End of restriction", 42: "No overtaking"}

# -----------------------
# Step 1: Load Image
# -----------------------
image_path = input("Enter image path: ")  # change to your test image
img = cv2.imread(image_path)
img = cv2.resize(img, (32, 32))
img = img / 255.0
img = np.expand_dims(img, axis=0)  # make it (1,32,32,3)

# -----------------------
# Step 2: Predict
# -----------------------
pred = model.predict(img)
class_index = np.argmax(pred)
print("Predicted class:", class_index)
print("Traffic Sign Label:", classes[class_index])