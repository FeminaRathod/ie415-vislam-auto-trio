import cv2
import numpy as np

from vislam import se3
from vislam.calibration import BOARD_DEFAULT, calibrate, make_board
from tests.helpers import render_plane

K_TRUE = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])


def test_charuco_calibration_recovers_intrinsics(tmp_path):
    board = make_board(BOARD_DEFAULT)
    px_per_m = 4000
    w = int(BOARD_DEFAULT["squares_x"] * BOARD_DEFAULT["square_m"] * px_per_m)
    h = int(BOARD_DEFAULT["squares_y"] * BOARD_DEFAULT["square_m"] * px_per_m)
    tex = board.generateImage((w, h), marginSize=0)
    tex = cv2.copyMakeBorder(tex, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    rng = np.random.default_rng(1)
    for k in range(30):
        R = se3.exp_SO3(np.radians([180 + rng.uniform(-35, 35), rng.uniform(-35, 35), rng.uniform(-20, 20)]))
        t = [rng.uniform(-0.08, 0.08), rng.uniform(-0.05, 0.05), rng.uniform(0.35, 0.6)]
        img = render_plane(tex, 1 / px_per_m, se3.make_T(R, t), K_TRUE, size=(1280, 720), background=200)
        cv2.imwrite(str(tmp_path / f"v{k:02d}.png"), img)
    calib, meta = calibrate(tmp_path, every_n=1)
    assert meta["n_views"] >= 15
    assert calib.rms_px < 0.5
    assert abs(calib.K[0, 0] - 1000) < 10 and abs(calib.K[1, 1] - 1000) < 10
    assert abs(calib.K[0, 2] - 640) < 10 and abs(calib.K[1, 2] - 360) < 10
