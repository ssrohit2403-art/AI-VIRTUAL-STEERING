"""
hand_steering.py
=================
Webcam-based virtual steering wheel for racing games.

Hold both hands up in front of your webcam as if gripping a real steering
wheel (any natural grip - fists, relaxed hands, fingers curled - it does
NOT matter, because tracking uses the stable palm/knuckle area, not finger
poses). Rotate both hands together like turning a wheel to steer. Move
both hands slightly toward the camera to accelerate, and slightly back
toward your body to brake/reverse.

Controls:
    C - calibrate (call this once you are holding your normal driving pose)
    Q - quit safely (releases all keys)

Requirements:
    pip install opencv-python mediapipe pydirectinput

Run:
    python hand_steering.py
"""

import time
import math
from collections import deque

import cv2
import mediapipe as mp
import pydirectinput

# pydirectinput normally waits ~0.1s after every single call, which would
# make steering feel laggy. We disable that pause because our own loop
# already paces itself (see MAIN LOOP) and we only call keyDown/keyUp when
# a state actually changes, not every frame.
pydirectinput.PAUSE = 0
pydirectinput.FAILSAFE = False  # don't abort if the mouse cursor drifts to a screen corner


# =====================================================================
# ============ ADJUSTABLE SETTINGS - TUNE THESE TO TASTE =============
# =====================================================================

# --- Camera / performance ---
CAM_INDEX = 0                 # change if you have multiple webcams
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
TARGET_FPS = 30
HAND_MODEL_COMPLEXITY = 0     # 0 = fastest/lightest model, 1 = more accurate but slower

# --- MediaPipe tracking confidence ---
MIN_DETECTION_CONFIDENCE = 0.7   # how sure MediaPipe must be to first detect a hand
MIN_TRACKING_CONFIDENCE = 0.6    # how sure MediaPipe must be to keep tracking a hand

# --- Steering ---
STEERING_SENSITIVITY = 1.0        # multiplier on the steering angle. Higher = more twitchy/sensitive
STEERING_DEAD_ZONE_DEG = 6.0       # +/- degrees around calibrated center treated as "STRAIGHT"
STEERING_RELEASE_MARGIN_DEG = 2.0  # hysteresis: how far back toward center you must move before a
                                    # direction key releases (prevents rapid A/D flicker at the edge)
STEERING_SMOOTHING_ALPHA = 0.35    # EMA smoothing factor for angle, 0-1. Higher = reacts faster
                                    # but jitters more. Lower = smoother but more lag.

# --- Acceleration / Brake (based on how close your hands are to the camera) ---
ACCEL_THRESHOLD = 0.12            # hands must appear this fraction LARGER than calibrated size
                                   # (i.e. moved this much closer to the camera) to trigger W
BRAKE_THRESHOLD = 0.12            # hands must appear this fraction SMALLER than calibrated size
                                   # (moved farther from the camera / pulled toward your body) for S
THROTTLE_RELEASE_MARGIN = 0.04    # hysteresis margin so W/S don't flicker on/off at the threshold
THROTTLE_SMOOTHING_ALPHA = 0.25   # EMA smoothing factor for the hand-size signal

# --- Tracking loss ---
MAX_MISSING_FRAMES = 10           # consecutive frames with fewer than 2 hands visible before
                                   # we release all keys and show "TRACKING LOST"

# --- Keys ---
CALIBRATION_KEY = ord('c')
QUIT_KEY = ord('q')

# =====================================================================
# =========================== END SETTINGS ============================
# =====================================================================


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Landmarks that make up the stable "palm" of the hand. Averaging these
# gives a point that barely moves whether your hand is open, closed into
# a fist, or gripping an imaginary wheel - unlike fingertips, which move a
# lot depending on finger pose. This is what makes the natural grip pose
# possible.
PALM_LANDMARKS = [
    mp_hands.HandLandmark.WRIST,
    mp_hands.HandLandmark.INDEX_FINGER_MCP,
    mp_hands.HandLandmark.MIDDLE_FINGER_MCP,
    mp_hands.HandLandmark.RING_FINGER_MCP,
    mp_hands.HandLandmark.PINKY_MCP,
]


class EMA:
    """Simple exponential moving average filter.

    We use EMA instead of a plain moving average (crude sliding-window
    average) because EMA:
      - needs no history buffer (just one stored value), so it's cheap,
      - reacts immediately to new input while still smoothing out noise,
      - is tuned with a single, intuitive "alpha" parameter (0-1):
            alpha close to 1  -> almost no smoothing, fast but jittery
            alpha close to 0  -> heavy smoothing, smooth but laggy
    """

    def __init__(self, alpha):
        self.alpha = alpha
        self.value = None

    def update(self, new_value):
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * new_value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self, value=None):
        self.value = value


class KeyManager:
    """Owns every keypress and guarantees safe key combinations.

    All key presses/releases in the whole program MUST go through this
    class. That is what guarantees:
      - A and D are never held at the same time
      - W and S are never held at the same time
      - every key can be released in one call (release_all), used both
        when tracking is lost and when the program exits
    """

    def __init__(self):
        self.held = set()

    def _press(self, key):
        if key not in self.held:
            pydirectinput.keyDown(key)
            self.held.add(key)

    def _release(self, key):
        if key in self.held:
            pydirectinput.keyUp(key)
            self.held.discard(key)

    def release_all(self):
        for key in list(self.held):
            self._release(key)

    def set_steering(self, direction):
        """direction: 'left', 'right', or 'straight'. Always releases the
        opposite key first, so A and D can never both be held."""
        if direction == "left":
            self._release("d")
            self._press("a")
        elif direction == "right":
            self._release("a")
            self._press("d")
        else:
            self._release("a")
            self._release("d")

    def set_throttle(self, state):
        """state: 'accel', 'brake', or 'coast'. Always releases the
        opposite key first, so W and S can never both be held."""
        if state == "accel":
            self._release("s")
            self._press("w")
        elif state == "brake":
            self._release("w")
            self._press("s")
        else:
            self._release("w")
            self._release("s")


def get_palm_center_and_size(landmarks, width, height):
    """Returns ((x, y) palm center in pixels, hand size in pixels).

    Palm center = average of wrist + 4 knuckle landmarks -> very stable
    regardless of finger pose (open hand, fist, wheel grip, etc).

    Hand size = pixel distance between wrist and middle-finger knuckle.
    As your hand moves closer to the camera it looks bigger in the frame
    (this distance grows); as it moves farther away it looks smaller
    (this distance shrinks). This gives us a simple, reliable stand-in
    for "distance from camera" without needing MediaPipe's less reliable
    absolute depth (z) values.
    """
    xs = [landmarks[p].x * width for p in PALM_LANDMARKS]
    ys = [landmarks[p].y * height for p in PALM_LANDMARKS]
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)

    wrist = landmarks[mp_hands.HandLandmark.WRIST]
    middle_mcp = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
    size = math.hypot((wrist.x - middle_mcp.x) * width,
                       (wrist.y - middle_mcp.y) * height)

    return (cx, cy), size


def normalize_angle(angle_deg):
    """Wrap an angle into the range (-180, 180]."""
    while angle_deg > 180:
        angle_deg -= 360
    while angle_deg <= -180:
        angle_deg += 360
    return angle_deg


def decide_steering(current_direction, angle_deg):
    """Hysteresis state machine for steering direction.

    Using separate "enter" and "exit" thresholds (rather than one single
    dead-zone boundary) stops the key from rapidly flickering on/off when
    the angle sits right at the edge of the dead zone.
    """
    left_enter = -STEERING_DEAD_ZONE_DEG
    right_enter = STEERING_DEAD_ZONE_DEG
    left_exit = -(STEERING_DEAD_ZONE_DEG - STEERING_RELEASE_MARGIN_DEG)
    right_exit = STEERING_DEAD_ZONE_DEG - STEERING_RELEASE_MARGIN_DEG

    if current_direction == "left":
        if angle_deg >= right_enter:
            return "right"
        if angle_deg > left_exit:
            return "straight"
        return "left"
    elif current_direction == "right":
        if angle_deg <= left_enter:
            return "left"
        if angle_deg < right_exit:
            return "straight"
        return "right"
    else:  # straight
        if angle_deg <= left_enter:
            return "left"
        if angle_deg >= right_enter:
            return "right"
        return "straight"


def decide_throttle(current_state, size_ratio):
    """Hysteresis state machine for accelerate/brake/coast, same idea as
    decide_steering but driven by hand-size ratio instead of angle."""
    accel_enter = 1.0 + ACCEL_THRESHOLD
    brake_enter = 1.0 - BRAKE_THRESHOLD
    accel_exit = 1.0 + (ACCEL_THRESHOLD - THROTTLE_RELEASE_MARGIN)
    brake_exit = 1.0 - (BRAKE_THRESHOLD - THROTTLE_RELEASE_MARGIN)

    if current_state == "accel":
        if size_ratio <= brake_enter:
            return "brake"
        if size_ratio < accel_exit:
            return "coast"
        return "accel"
    elif current_state == "brake":
        if size_ratio >= accel_enter:
            return "accel"
        if size_ratio > brake_exit:
            return "coast"
        return "brake"
    else:  # coast
        if size_ratio >= accel_enter:
            return "accel"
        if size_ratio <= brake_enter:
            return "brake"
        return "coast"


def draw_hud(frame, info):
    """Draws all the debug text/graphics described in the requirements."""
    h, w = frame.shape[:2]
    y = 24
    line_gap = 24

    def put(text, color=(255, 255, 255)):
        nonlocal y
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        y += line_gap

    # Top-left status block
    put(f"FPS: {info['fps']:.1f}")
    put("CALIBRATED" if info["calibrated"] else "NOT CALIBRATED - press C",
        (0, 255, 0) if info["calibrated"] else (0, 165, 255))

    if info["tracking_lost"]:
        put("TRACKING LOST", (0, 0, 255))
    else:
        put(f"Raw angle: {info['raw_angle']:.1f} deg")
        put(f"Smoothed/calibrated angle: {info['smoothed_angle']:.1f} deg")
        put(f"Throttle (size ratio): {info['size_ratio']:.2f}")

    # Driving state (big, centered-ish, top area)
    steer_text = {"left": "LEFT", "right": "RIGHT", "straight": "STRAIGHT"}[info["steer_state"]]
    throttle_text = {"accel": "ACCELERATE", "brake": "BRAKE / REVERSE", "coast": "COAST"}[info["throttle_state"]]

    steer_color = {"left": (255, 0, 0), "right": (0, 255, 255), "straight": (200, 200, 200)}[info["steer_state"]]
    throttle_color = {"accel": (0, 255, 0), "brake": (0, 0, 255), "coast": (200, 200, 200)}[info["throttle_state"]]

    cv2.putText(frame, throttle_text, (w - 300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, throttle_color, 2, cv2.LINE_AA)
    cv2.putText(frame, steer_text, (w - 300, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, steer_color, 2, cv2.LINE_AA)

    # Key states
    keys_text = "Keys held: " + (", ".join(sorted(k.upper() for k in info["held_keys"])) or "none")
    cv2.putText(frame, keys_text, (w - 300, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)

    # Line between the two hands, if both are visible
    if info.get("left_point") and info.get("right_point"):
        lp = tuple(int(v) for v in info["left_point"])
        rp = tuple(int(v) for v in info["right_point"])
        cv2.line(frame, lp, rp, (255, 0, 255), 3)
        cv2.circle(frame, lp, 6, (255, 0, 255), -1)
        cv2.circle(frame, rp, 6, (255, 0, 255), -1)


def main():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    key_manager = KeyManager()

    angle_ema = EMA(STEERING_SMOOTHING_ALPHA)
    size_ema = EMA(THROTTLE_SMOOTHING_ALPHA)

    calibrated = False
    neutral_angle = 0.0
    neutral_size = 1.0

    steer_state = "straight"
    throttle_state = "coast"

    missing_frames = 0
    tracking_lost = False

    prev_time = time.time()
    fps = 0.0

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=HAND_MODEL_COMPLEXITY,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        ) as hands:

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                # Mirror the frame so it behaves like a mirror: your real
                # left hand appears on the left side of the preview, and
                # rotating the wheel clockwise in real life looks clockwise
                # on screen too. All later left/right logic assumes this.
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)

                left_point = None
                right_point = None
                raw_angle = 0.0
                smoothed_angle = 0.0
                size_ratio = 1.0

                hands_detected = results.multi_hand_landmarks or []
                if len(hands_detected) >= 2:
                    missing_frames = 0
                    tracking_lost = False

                    # Draw landmarks for both hands
                    for hand_landmarks in hands_detected:
                        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    # Only use the first two detected hands
                    centers_sizes = [
                        get_palm_center_and_size(hl.landmark, w, h) for hl in hands_detected[:2]
                    ]
                    # Sort by x position on the (already mirrored) frame:
                    # smaller x = appears on the left = your left hand.
                    centers_sizes.sort(key=lambda cs: cs[0][0])
                    (left_point, left_size), (right_point, right_size) = centers_sizes

                    dx = right_point[0] - left_point[0]
                    dy = right_point[1] - left_point[1]
                    raw_angle = math.degrees(math.atan2(dy, dx))

                    avg_size = (left_size + right_size) / 2.0

                    if calibrated:
                        relative_angle = normalize_angle(raw_angle - neutral_angle)
                        smoothed_angle = angle_ema.update(relative_angle) * STEERING_SENSITIVITY

                        smoothed_size = size_ema.update(avg_size)
                        size_ratio = smoothed_size / neutral_size if neutral_size > 0 else 1.0

                        steer_state = decide_steering(steer_state, smoothed_angle)
                        throttle_state = decide_throttle(throttle_state, size_ratio)

                        key_manager.set_steering(steer_state)
                        key_manager.set_throttle(throttle_state)
                    else:
                        # Not calibrated yet: track values so the display
                        # is live, but never send any key presses.
                        smoothed_angle = angle_ema.update(raw_angle)
                        size_ema.update(avg_size)
                        steer_state = "straight"
                        throttle_state = "coast"
                        key_manager.set_steering("straight")
                        key_manager.set_throttle("coast")
                else:
                    missing_frames += 1
                    if missing_frames > MAX_MISSING_FRAMES:
                        tracking_lost = True
                        key_manager.release_all()
                        steer_state = "straight"
                        throttle_state = "coast"
                        angle_ema.reset()
                        size_ema.reset()

                # FPS calculation
                now = time.time()
                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    instant_fps = 1.0 / dt
                    fps = fps * 0.9 + instant_fps * 0.1 if fps > 0 else instant_fps

                draw_hud(frame, {
                    "fps": fps,
                    "calibrated": calibrated,
                    "tracking_lost": tracking_lost,
                    "raw_angle": raw_angle,
                    "smoothed_angle": smoothed_angle,
                    "size_ratio": size_ratio,
                    "steer_state": steer_state,
                    "throttle_state": throttle_state,
                    "held_keys": key_manager.held,
                    "left_point": left_point,
                    "right_point": right_point,
                })

                cv2.imshow("Hand Steering", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == QUIT_KEY:
                    break
                elif key == CALIBRATION_KEY and left_point is not None and right_point is not None:
                    neutral_angle = raw_angle
                    neutral_size = (left_size + right_size) / 2.0
                    if neutral_size <= 0:
                        neutral_size = 1.0
                    angle_ema.reset()
                    size_ema.reset()
                    calibrated = True
                    steer_state = "straight"
                    throttle_state = "coast"

    finally:
        # This block runs no matter how the loop above ends (normal quit,
        # error, camera failure) so keys never stay stuck down.
        key_manager.release_all()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()