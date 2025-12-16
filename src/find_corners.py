import cv2 as cv
import numpy as np
import glob
import os
import random

def find_corners(images_list=None, images_folder=None, rows=None, columns=None, world_scaling=None, save_file='cam1_points.npz'):

    # Load images from folder if no images_list  provided
    if images_list is None and images_folder is not None:
        images_list = sorted(glob.glob(images_folder))
    elif images_list is None:
        raise ValueError("Either images or images_folder must be provided.")

    images = []

    for imname in images_list:
        im = cv.imread(imname, 1)
        images.append(im)

    # criteria used by checkerboard pattern detector.
    # Change this if the code can't find the checkerboard
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # (We set these params on function call)
    # rows = 7  # number of checkerboard rows.
    # columns = 10  # number of checkerboard columns.
    # world_scaling = 0.025  # change this to the real world square size. Or not.

    # Create a 3D grid of checkerboard corner positions in real-world units (z=0 plane).
    # Used later to match with detected 2D image corners.
    objp = np.zeros((rows * columns, 3), np.float32)
    objp[:, :2] = np.mgrid[0:rows, 0:columns].T.reshape(-1, 2)
    objp = world_scaling * objp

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

            # cv.imshow('img', frame)
            cv.imshow('img', cv.resize(frame, None, fx=0.3, fy=0.3, interpolation=cv.INTER_AREA))
            # Uncomment line below if you want to see pictures

            cv.waitKey(500)

            objpoints.append(objp)
            imgpoints.append(corners)

    # Go up one dir to project dir
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_path = os.path.join(project_root, 'data')

    os.makedirs(data_path, exist_ok=True)
    np.savez(os.path.join(data_path, save_file), objpoints=objpoints, imgpoints=imgpoints, width = images[0].shape[1], height = images[0].shape[0])
    print(f"{len(imgpoints)} Ecken gespeichert in {data_path, save_file}")





if __name__ == "__main__":

    random_files_cam1 = random.sample(glob.glob('../img/calibration/cam1/*.*'), 10)
    random_files_cam2 = random.sample(glob.glob('../img/calibration/cam2/*.*'), 10)

    find_corners(images_names=random_files_cam1, rows=7, columns=10, world_scaling=0.025, save_file='../data/cam1_points.npz')
    find_corners(images_names=random_files_cam2, rows=7, columns=10, world_scaling=0.025, save_file='../data/cam2_points.npz')

    #find_corners(images_folder='../img/calibration/cam1/*.*', rows=7, columns=10, world_scaling=0.025, save_file='../data/cam1_points.npz')
    #find_corners(images_folder='../img/calibration/cam2/*.*', rows=7, columns=10, world_scaling=0.025, save_file='../data/cam2_points.npz')