import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# ---------------------------------------------
# 1️⃣ PATH SETTINGS
# ---------------------------------------------
DATASET_DIR = "dataset/"   # Folder:
                           # dataset/laugh/img1.jpg
                           # dataset/sad/img1.jpg
                           # dataset/angry/img1.jpg
                           # dataset/cool/img1.jpg

EMOTIONS = ["laugh", "sad", "angry", "cool"]
IMG_SIZE = (100, 100)       # Resize all images

# ---------------------------------------------
# 2️⃣ IMAGE AUGMENTATION FUNCTION
# ---------------------------------------------
def augment_image(img):
    rows, cols = img.shape

    aug_imgs = []

    # Rotate images
    for angle in [5, -5, 10, -10]:
        M = cv2.getRotationMatrix2D((cols//2, rows//2), angle, 1)
        aug_imgs.append(cv2.warpAffine(img, M, (cols, rows)))

    # Flip
    aug_imgs.append(cv2.flip(img, 1))

    # Change brightness
    for b in [30, -30]:
        aug_imgs.append(cv2.convertScaleAbs(img, alpha=1, beta=b))

    # Zoom crop
    zoom = img[10:90, 10:90]
    zoom = cv2.resize(zoom, IMG_SIZE)
    aug_imgs.append(zoom)

    return aug_imgs

# ---------------------------------------------
# 3️⃣ LOAD + AUGMENT ALL DATA
# ---------------------------------------------
X = []
y = []

for label, emotion in enumerate(EMOTIONS):
    img_path = os.path.join(DATASET_DIR, emotion)
    files = os.listdir(img_path)

    if len(files) < 1:
        print("❌ ERROR: No image found in", img_path)
        continue

    # Only 1 image required
    image = cv2.imread(os.path.join(img_path, files[0]), cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, IMG_SIZE)

    # Add original
    X.append(image.flatten())
    y.append(label)

    # Add augmented images
    aug_imgs = augment_image(image)
    for a in aug_imgs:
        X.append(a.flatten())
        y.append(label)

    print(f"Loaded + augmented → {emotion}: {1 + len(aug_imgs)} images")

X = np.array(X)
y = np.array(y)

print("\nTotal images after augmentation:", len(X))

# ---------------------------------------------
# 4️⃣ PCA DIMENSION REDUCTION (FIXED)
# ---------------------------------------------
pca = PCA(n_components=20, whiten=True)  # <= FIXED, NO ERROR
X_pca = pca.fit_transform(X)

# ---------------------------------------------
# 5️⃣ TRAIN TEST SPLIT
# ---------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)

# ---------------------------------------------
# 6️⃣ TRAIN SVM CLASSIFIER
# ---------------------------------------------
clf = SVC(kernel="rbf", C=50, gamma=0.001)
clf.fit(X_train, y_train)

# ---------------------------------------------
# 7️⃣ PREDICT
# ---------------------------------------------
y_pred = clf.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ---------------------------------------------
# 8️⃣ DISPLAY PREDICTED IMAGES
# ---------------------------------------------
def show_results(X_test, y_test, y_pred):
    plt.figure(figsize=(8, 6))

    for i in range(8):
        plt.subplot(2, 4, i+1)
        # Reverse PCA to show face
        img = pca.inverse_transform(X_test[i]).reshape(100, 100)
        plt.imshow(img, cmap="gray")
        plt.title(f"pred: {EMOTIONS[y_pred[i]]}\ntrue: {EMOTIONS[y_test[i]]}")
        plt.axis("off")

    plt.show()

show_results(X_test, y_test, y_pred)
