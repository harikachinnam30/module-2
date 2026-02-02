import cv2
import numpy as np
import glob

# =============================
# Chessboard settings
# =============================
chessboard_size = (9, 6)   # (columns, rows) of inner corners
square_size = 0.025        # size of one square in meters (e.g. 2.5 cm)

# =============================
# Prepare object points
# =============================
objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
objp *= square_size

objpoints = []  # 3D real world points
imgpoints = []  # 2D image points

# =============================
# Load calibration images
# =============================
images = glob.glob("calib_images/*.jpg")  # folder with chessboard images

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Find chessboard corners
    ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

    if ret:
        objpoints.append(objp)

        # Refine corner locations
        corners2 = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )
        imgpoints.append(corners2)

        # Draw and display corners (optional)
        cv2.drawChessboardCorners(img, chessboard_size, corners2, ret)
        cv2.imshow('Corners', img)
        cv2.waitKey(200)

cv2.destroyAllWindows()

# =============================
# Calibration
# =============================
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    gray.shape[::-1],
    None,
    None
)

# =============================
# Results
# =============================
print("\n=== Calibration Results ===")
print("Reprojection Error:", ret)

print("\nIntrinsic Matrix (Camera Matrix):")
print(camera_matrix)

print("\nDistortion Coefficients:")
print(dist_coeffs)

# Save results
np.save("camera_matrix.npy", camera_matrix)
np.save("dist_coeffs.npy", dist_coeffs)

print("\nSaved camera_matrix.npy and dist_coeffs.npy")