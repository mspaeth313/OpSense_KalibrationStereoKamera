import cv2 as cv
import glob
import numpy as np
import os


def calibrate_camera(images_folder):

    images_names = sorted(glob.glob(images_folder))
    images = []
    for imname in images_names:
        im = cv.imread(imname, 1)
        images.append(im)

    # criteria used by checkerboard pattern detector.
    # Change this if the code can't find the checkerboard
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    rows = 7  # number of checkerboard rows.
    columns = 10  # number of checkerboard columns.
    world_scaling = 0.025  # change this to the real world square size. Or not.

    # coordinates of squares in the checkerboard world space
    objp = np.zeros((rows * columns, 3), np.float32)
    objp[:, :2] = np.mgrid[0:rows, 0:columns].T.reshape(-1, 2)
    objp = world_scaling * objp

    # frame dimensions. Frames should be the same size.
    width = images[0].shape[1]
    height = images[0].shape[0]

    # Pixel coordinates of checkerboards
    imgpoints = []  # 2d points in image plane.

    # coordinates of the checkerboard in checkerboard world space.
    objpoints = []  # 3d point in real world space

    for frame in images:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # find the checkerboard
        ret, corners = cv.findChessboardCorners(gray, (rows, columns), None)

        if ret == True:
            # Convolution size used to improve corner detection. Don't make this too large.
            conv_size = (11, 11)

            # opencv can attempt to improve the checkerboard coordinates
            corners = cv.cornerSubPix(gray, corners, conv_size, (-1, -1), criteria)
            cv.drawChessboardCorners(frame, (rows, columns), corners, ret)
            cv.imshow('img', frame)
            k = cv.waitKey(500)

            objpoints.append(objp)
            imgpoints.append(corners)

    ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, (width, height), None, None)

    print('rmse:', ret)
    print('camera matrix:\n', mtx)
    print('distortion coeffs:', dist)
    # print('Rs:\n', rvecs)
    # print('Ts:\n', tvecs)

    return mtx, dist


# Absoluter Pfad zum Projektordner (eine Ebene über /src)
project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# Pfad zu den Bildern
images_folder = os.path.join(project_path, 'img', 'calibration')

print('Calibration of Camera 1:')
mtx1, dist1 = calibrate_camera(images_folder = os.path.join(images_folder, 'cam1', '*.*'))
print('Calibration of Camera 2:')
mtx2, dist2 = calibrate_camera(images_folder = os.path.join(images_folder, 'cam2', '*.*'))

# Naechste Implementierung:
# Uebergabe an calibrate camera aendern, sodass man die Liste an Bildern uebergibt. Macht es einfacher fuer spaeter mti dynamischer Anzahl
