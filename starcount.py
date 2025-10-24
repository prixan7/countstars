import cv2
import numpy as np

# ---------------------------
# CONFIGURATION
# ---------------------------
IMAGE_PATH = "sample/stars.jpg"  # Your night sky image
OUTPUT_PATH = "output"           # Folder to save output
MIN_STAR_AREA = 5                # Minimum area to consider a bright spot a star

# Create output folder
import os
os.makedirs(OUTPUT_PATH, exist_ok=True)

# ---------------------------
# LOAD IMAGE
# ---------------------------
img = cv2.imread(IMAGE_PATH)
if img is None:
    print("⚠️ Could not load image. Check the path!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ---------------------------
# ENHANCE BRIGHT SPOTS
# ---------------------------
# Increase contrast to highlight stars
gray = cv2.equalizeHist(gray)

# Apply threshold: stars are bright spots
_, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

# Optional: remove very tiny noise
kernel = np.ones((2,2), np.uint8)
thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

# ---------------------------
# FIND CONTOURS (STARS)
# ---------------------------
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Filter by size
star_contours = [c for c in contours if cv2.contourArea(c) >= MIN_STAR_AREA]

# Draw detected stars
for c in star_contours:
    x, y, w, h = cv2.boundingRect(c)
    cv2.circle(img, (x + w//2, y + h//2), max(w, h)//2, (0, 255, 0), 1)

# Count
count = len(star_contours)
cv2.putText(img, f"Stars detected: {count}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

print(f"✅ Stars detected: {count}")

# Show result
cv2.imshow("Stars Detected", img)
cv2.imshow("Threshold", thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save result
cv2.imwrite(os.path.join(OUTPUT_PATH, f"stars_detected.jpg"), img)
