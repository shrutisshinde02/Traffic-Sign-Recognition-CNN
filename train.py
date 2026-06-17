import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# -----------------------
# Step 1: Load Dataset
# -----------------------
data_path = "dataset/Train"
classes = 43

images = []
labels = []

print("Loading dataset...")

for i in range(classes):
    path = os.path.join(data_path, str(i))
    
    if not os.path.exists(path):
        print(f"Folder missing: {path}")
        continue
    
    for img in os.listdir(path):
        img_path = os.path.join(path, img)
        
        try:
            image = cv2.imread(img_path)
            image = cv2.resize(image, (32, 32))
            images.append(image)
            labels.append(i)
            
        except:
            print("Error loading image:", img_path)

# -----------------------
# Step 2: Prepare Data
# -----------------------
images = np.array(images, dtype="float32") / 255.0  # Normalize
labels = np.array(labels)

# Convert labels to categorical (one-hot)
labels = to_categorical(labels, classes)

# Split into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    images, labels, test_size=0.2, random_state=42
)

print("Dataset Loaded and Prepared!")
print("Training data shape:", X_train.shape)
print("Validation data shape:", X_val.shape)

# -----------------------
# Step 3: Build CNN Model
# -----------------------
model = Sequential()

# Convolution + Pooling Layer 1
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)))
model.add(MaxPooling2D(pool_size=(2,2)))

# Convolution + Pooling Layer 2
model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

# Convolution + Pooling Layer 3
model.add(Conv2D(128, (3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

# Flatten for Dense layers
model.add(Flatten())

# Fully Connected Layer
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))  # Prevent overfitting

# Output Layer
model.add(Dense(classes, activation='softmax'))

# -----------------------
# Step 4: Compile Model
# -----------------------
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

print(model.summary())

# -----------------------
# Step 5: Train Model
# -----------------------
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=64,
    validation_data=(X_val, y_val)
)

# -----------------------
# Step 6: Save Model
# -----------------------
if not os.path.exists("model"):
    os.makedirs("model")

model.save("model/traffic_sign_model.h5")
print("Model saved successfully!")