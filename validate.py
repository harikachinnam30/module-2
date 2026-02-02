import cv2
import numpy as np

# ===============================
# 1. Known camera intrinsics
# ===============================
K = np.array([
    [757.54370556,    0.0, 380.60272229],   # fx,  0, cx
    [   0.0, 754.46454607, 498.1712807],   # 0, fy, cy
    [   0.0,    0.0,   1.0]
])

fx = K[0, 0]
fy = K[1, 1]

# ===============================
# 2. Known object distance
# ===============================
Z = 2000.0  # distance in mm

# ===============================
# 3. Load image
# ===============================
img = cv2.imread("validate.jpg")
if img is None:
    raise IOError("Image not found!")

# ===============================
# 4. Select bounding box manually
#    (You can replace this with detection code)
# ===============================
bbox = cv2.selectROI("Select Object", img, showCrosshair=True)
cv2.destroyAllWindows()

x, y, w, h = bbox

# ===============================
# 5. Convert pixel size → real size
# ===============================
real_width_mm = (w * Z) / fx
real_height_mm = (h * Z) / fy

# ===============================
# 6. Display results
# ===============================
print("Pixel width:", w)
print("Pixel height:", h)
print(f"Image width:  {real_width_mm:.2f} mm")
print(f"Image height: {real_height_mm:.2f} mm")

print(((real_width_mm - 84.14)/84.14) * 100)
print(((real_height_mm - 51.7)/84.14) * 100)

# ===============================
# 7. Draw result on image
# ===============================
cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

text = f"{real_width_mm:.1f}mm x {real_height_mm:.1f}mm"
cv2.putText(img, text, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

cv2.imshow("Measurement", img)
cv2.waitKey(0)
cv2.destroyAllWindows()