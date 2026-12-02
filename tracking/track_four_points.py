"""
Four-point tracking of a cross marker in an image sequence (smartphone tensile test).

The operator clicks, on the first image, the two ends of the horizontal (transverse) arm and of the
vertical (axial) arm of the '+' marker, and two points of known separation for the scale (two ruler
graduations, or any two points whose distance is known). The four arm points are refined to sub-pixel
accuracy on the first image and followed from image to image by pyramidal Lucas-Kanade optical flow.
For every image the script writes the axial and transverse arm lengths in millimetres, using the scale
of the first image only.

Output CSV (one row per image, in file-name order):
    filename, axial_mm, transverse_mm
This is the format read by code/poisson_core.py. The analysis takes the time of each image from the
file name (IMG_YYYYMMDD_HHMMSS.jpg, as written by the camera), so keep the original names.

Usage:
    python tracking/track_four_points.py IMAGE_FOLDER [--output result.csv] [--calibration-mm 24] [--review]

Keys in the selection windows: W A S D or the arrow keys pan the view, the mouse clicks a point,
Enter or Space confirms, Esc cancels. With --review every tracked image is shown before it is accepted
(Space or y accepts, n re-clicks the arm ends on that image, q stops).

Tracking parameters (Table 1 of the article): Lucas-Kanade window 21 x 21 px, 3 pyramid levels,
30 iterations or eps = 0.01; sub-pixel refinement on the first image with a 10 x 10 px search window,
no zero zone, 40 iterations or eps = 0.001. Tracking stops at the first image where a point is lost.
"""
import argparse
import csv
import glob
import os
import re

import cv2
import numpy as np
from tqdm import tqdm


def sort_nicely(names):
    """Sort file names in natural order (IMG_2 before IMG_10)."""
    convert = lambda text: int(text) if text.isdigit() else text.lower()
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)]
    return sorted(names, key=alphanum_key)


def refine_points(gray_img, points, win_size=(10, 10), zero_zone=(-1, -1), criteria=None):
    """Refine points to sub-pixel accuracy. points: float32 array of shape (N, 1, 2)."""
    if criteria is None:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    return cv2.cornerSubPix(gray_img, points, win_size, zero_zone, criteria)


def pan_and_select_points(img, window_name, num_points, viewport_size=(1600, 900)):
    """Show a large image in a pannable window and return num_points clicked points (image coordinates)."""
    h_img, w_img = img.shape[:2]
    vw, vh = viewport_size
    vw = min(vw, w_img)
    vh = min(vh, h_img)
    x_off, y_off = (w_img - vw) // 2, (h_img - vh) // 2      # the view starts at the centre of the image

    points = []

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < num_points:
            img_x = x + x_off                                    # window coordinates -> image coordinates
            img_y = y + y_off
            points.append((img_x, img_y))
            print(f"Point {len(points)}: ({img_x}, {img_y})")

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    print(f"Use WASD or arrow keys to pan. Click to select {num_points} points. Press Enter to confirm.")

    while True:
        viewport = img[y_off:y_off + vh, x_off:x_off + vw].copy()
        for (px, py) in points:
            if x_off <= px < x_off + vw and y_off <= py < y_off + vh:
                cv2.circle(viewport, (px - x_off, py - y_off), 6, (0, 0, 255), -1)
        cv2.imshow(window_name, viewport)
        key = cv2.waitKey(30) & 0xFF

        if key == 27:                                            # Esc: cancel
            print("User canceled.")
            points = []
            break
        elif key in [13, 32]:                                    # Enter or Space: confirm
            if len(points) == num_points:
                print("Points selection confirmed.")
                break
            else:
                print(f"Please select {num_points} points before confirming.")
        elif key in [ord('w'), 82]:                              # pan up
            y_off = max(y_off - 50, 0)
        elif key in [ord('s'), 84]:                              # pan down
            y_off = min(y_off + 50, h_img - vh)
        elif key in [ord('a'), 81]:                              # pan left
            x_off = max(x_off - 50, 0)
        elif key in [ord('d'), 83]:                              # pan right
            x_off = min(x_off + 50, w_img - vw)

    cv2.destroyWindow(window_name)
    return points


def pan_and_review(img, tracked_pts, title, viewport_size=(1200, 800)):
    """Show the tracked points on an image. Returns 'accept' (Space or y), 'reclick' (n) or 'quit' (q)."""
    h_img, w_img = img.shape[:2]
    vw, vh = viewport_size
    vw = min(vw, w_img); vh = min(vh, h_img)
    x_off, y_off = 0, 0
    pts = np.array(tracked_pts).reshape(-1, 2)

    while True:
        viewport = img[y_off:y_off + vh, x_off:x_off + vw].copy()
        for i, (px, py) in enumerate(pts):                       # red: horizontal arm; blue: vertical arm
            if x_off <= px < x_off + vw and y_off <= py < y_off + vh:
                cx, cy = int(px - x_off), int(py - y_off)
                color = (0, 0, 255) if i <= 1 else (255, 0, 0) if i <= 3 else (0, 255, 0)
                cv2.circle(viewport, (cx, cy), 6, color, -1)
        cv2.putText(viewport, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow("Review Tracking (Space=ok, n=reclick, q=quit)", viewport)
        key = cv2.waitKey(30) & 0xFF

        if key == ord('q'):
            return 'quit'
        elif key == ord('n'):
            return 'reclick'
        elif key == 32 or key == ord('y'):
            return 'accept'
        elif key in [ord('w'), 82]:
            y_off = max(y_off - 50, 0)
        elif key in [ord('s'), 84]:
            y_off = min(y_off + 50, h_img - vh)
        elif key in [ord('a'), 81]:
            x_off = max(x_off - 50, 0)
        elif key in [ord('d'), 83]:
            x_off = min(x_off + 50, w_img - vw)


def track(image_folder, output_csv, calibration_mm=24.0, review=False):
    """Track the four arm ends through the images of image_folder and write output_csv."""
    image_files = sort_nicely(glob.glob(os.path.join(image_folder, "*.*")))
    if len(image_files) == 0:
        print(f"No images found in {image_folder}")
        return
    print(f"Found {len(image_files)} images in {image_folder}")

    first_img = cv2.imread(image_files[0])
    if first_img is None:
        print("Failed to read first image.")
        return

    # operator input on the first image: arm ends and the two scale points
    hor_points = pan_and_select_points(first_img, "Click 2 endpoints of the HORIZONTAL arm of the '+' sign, then wait.", 2)
    ver_points = pan_and_select_points(first_img, "Click 2 endpoints of the VERTICAL arm of the '+' sign, then wait.", 2)
    cal_points = pan_and_select_points(first_img, "Click ruler calibration points", 2)

    # scale fixed on the first image: millimetres per pixel
    cal_points_np = np.array(cal_points, dtype=np.float32).reshape(-1, 1, 2)
    calib_px0 = float(np.linalg.norm(cal_points_np[0, 0] - cal_points_np[1, 0]))
    scale_mm_per_px = calibration_mm / calib_px0

    # points 0-1: horizontal (transverse) arm; points 2-3: vertical (axial) arm
    pts_to_track = np.array(hor_points + ver_points, dtype=np.float32).reshape(-1, 1, 2)
    lk_params = dict(winSize=(21, 21), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    prev_img_gray = cv2.cvtColor(first_img, cv2.COLOR_BGR2GRAY)
    prev_pts = refine_points(prev_img_gray, pts_to_track)       # sub-pixel refinement, first image only

    results_px = []                                              # (file name, axial px, transverse px)
    frames = enumerate(image_files)
    if not review:
        frames = tqdm(frames, total=len(image_files), desc="Processing frames", unit="frame")

    for idx, fname in frames:
        img = cv2.imread(fname)
        if img is None:
            print(f"Warning: failed to read {fname}, skipping.")
            continue
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if idx == 0:
            tracked_pts = prev_pts
        else:
            # optical flow from the previous image; stop at the first lost point
            tracked_pts, st, err = cv2.calcOpticalFlowPyrLK(prev_img_gray, img_gray, prev_pts, None, **lk_params)
            if tracked_pts is None or st is None or np.any(st == 0):
                print(f"Tracking lost at frame {idx} ({fname}), stopping.")
                break

        if review:
            quit_flag = False
            while True:
                action = pan_and_review(img, tracked_pts, f"Frame {idx+1}/{len(image_files)}")
                if action == 'quit':
                    print("User quit during review.")
                    quit_flag = True
                    break
                elif action == 'accept':
                    break
                elif action == 'reclick':
                    print(f"Re-click points on frame {idx+1}: {fname}")
                    hor_points = pan_and_select_points(img, "Re-click horizontal endpoints", 2)
                    ver_points = pan_and_select_points(img, "Re-click vertical endpoints", 2)
                    tracked_pts = np.array(hor_points + ver_points, dtype=np.float32).reshape(-1, 1, 2)
            if quit_flag:
                break

        transverse_px = np.linalg.norm(tracked_pts[0][0] - tracked_pts[1][0])   # horizontal arm
        axial_px = np.linalg.norm(tracked_pts[2][0] - tracked_pts[3][0])        # vertical arm
        results_px.append((os.path.basename(fname), axial_px, transverse_px))

        prev_img_gray = img_gray.copy()
        prev_pts = tracked_pts.reshape(-1, 1, 2)

    cv2.destroyAllWindows()
    if len(results_px) < 1:
        print("No valid frames processed, exiting.")
        return

    results_mm = [[fname, axial_px * scale_mm_per_px, transverse_px * scale_mm_per_px]
                  for (fname, axial_px, transverse_px) in results_px]
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    with open(output_csv, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'axial_mm', 'transverse_mm'])
        writer.writerows(results_mm)
    print(f"Processed {len(results_mm)} frames.")
    print(f"Results saved to {output_csv}")


def main():
    ap = argparse.ArgumentParser(description="Four-point tracking of a cross marker in an image sequence.")
    ap.add_argument("images", help="folder with the images of one test (original camera file names)")
    ap.add_argument("--output", help="output CSV (default: <folder name>.csv next to the folder)")
    ap.add_argument("--calibration-mm", type=float, default=24.0,
                    help="distance in mm between the two scale points clicked on the first image (default 24)")
    ap.add_argument("--review", action="store_true", help="show every tracked image for confirmation")
    a = ap.parse_args()
    folder = os.path.normpath(a.images)
    out = a.output or os.path.join(os.path.dirname(folder), os.path.basename(folder) + ".csv")
    track(folder, out, a.calibration_mm, a.review)


if __name__ == "__main__":
    main()
