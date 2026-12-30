
import cv2
import mediapipe as mp
import numpy as np
import math
import time

# =====================================================
# FUTURISTIC HAND TRACKING AR INTERFACE - VERSION 2.0
# Python 3.10.9
# =====================================================

# ---------------- CONFIGURATION ----------------------

WIDTH = 1280
HEIGHT = 800
WINDOW_NAME = "FUTURISTIC HAND TRACKING AR INTERFACE"

CAMERA_INDEX = 0
PINCH_THRESHOLD = 0.045
CLICK_DELAY = 0.65
GESTURE_DELAY = 1.2

# ---------------- MEDIAPIPE --------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ---------------- CAMERA ----------------------------

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera permissions.")

# ---------------- APPLICATION STATE -----------------

menu_open = True
selected_button = "NONE"

slider_value = 50
zoom = 1.0

cube_rotation = 0.0
cube_pitch = 0.25
auto_rotation = 0.0

cursor_x = WIDTH // 2
cursor_y = HEIGHT // 2

smooth_x = cursor_x
smooth_y = cursor_y

last_click = 0
last_gesture = 0
previous_pinch = False
previous_fist = False

two_hand_distance = None

color_index = 0

COLORS = [
    (255, 210, 40),
    (255, 80, 220),
    (60, 255, 130),
    (255, 130, 40)
]

# ---------------- BUTTONS ---------------------------

buttons = [
    {"name": "CUBE", "x": 55, "y": 230, "w": 220, "h": 65},
    {"name": "COLOR", "x": 55, "y": 315, "w": 220, "h": 65},
    {"name": "RESET", "x": 55, "y": 400, "w": 220, "h": 65}
]

# =====================================================
# HELPER FUNCTIONS
# =====================================================

def distance(p1, p2, width=WIDTH, height=HEIGHT):
    dx = (p1.x - p2.x) * width
    dy = (p1.y - p2.y) * height
    return math.sqrt(dx * dx + dy * dy)


def fingers_up(hand):
    """Count extended fingers, excluding thumb."""
    landmarks = hand.landmark

    count = 0

    finger_pairs = [
        (8, 6),
        (12, 10),
        (16, 14),
        (20, 18)
    ]

    for tip, pip in finger_pairs:
        if landmarks[tip].y < landmarks[pip].y:
            count += 1

    return count


def is_open_palm(hand):
    return fingers_up(hand) >= 4


def is_fist(hand):
    return fingers_up(hand) == 0


def inside_button(x, y, button):
    return (
        button["x"] <= x <= button["x"] + button["w"]
        and
        button["y"] <= y <= button["y"] + button["h"]
    )


def rounded_rectangle(frame, x, y, w, h, color,
                      radius=15, thickness=-1):

    radius = min(radius, w // 2, h // 2)

    if thickness == -1:
        cv2.rectangle(
            frame,
            (x + radius, y),
            (x + w - radius, y + h),
            color,
            -1
        )
        cv2.rectangle(
            frame,
            (x, y + radius),
            (x + w, y + h - radius),
            color,
            -1
        )

        cv2.circle(frame, (x + radius, y + radius),
                   radius, color, -1)
        cv2.circle(frame, (x + w - radius, y + radius),
                   radius, color, -1)
        cv2.circle(frame, (x + radius, y + h - radius),
                   radius, color, -1)
        cv2.circle(frame, (x + w - radius, y + h - radius),
                   radius, color, -1)

    else:
        cv2.rectangle(
            frame,
            (x + radius, y),
            (x + w - radius, y + h),
            color,
            thickness
        )
        cv2.rectangle(
            frame,
            (x, y + radius),
            (x + w, y + h - radius),
            color,
            thickness
        )
        cv2.ellipse(frame, (x + radius, y + radius),
                    (radius, radius), 180, 0, 90,
                    color, thickness)
        cv2.ellipse(frame, (x + w - radius, y + radius),
                    (radius, radius), 270, 0, 90,
                    color, thickness)
        cv2.ellipse(frame, (x + radius, y + h - radius),
                    (radius, radius), 90, 0, 90,
                    color, thickness)
        cv2.ellipse(frame, (x + w - radius, y + h - radius),
                    (radius, radius), 0, 0, 90,
                    color, thickness)


def draw_panel(frame, x, y, w, h):
    overlay = frame.copy()

    rounded_rectangle(
        overlay, x, y, w, h,
        (18, 27, 42), 18
    )

    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    rounded_rectangle(
        frame, x, y, w, h,
        (255, 190, 40), 18, 1
    )


def draw_text(frame, text, x, y, size=0.65,
              color=(255, 255, 255), thickness=2):

    cv2.putText(
        frame,
        str(text),
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_button(frame, button, hover=False, active=False):

    x = button["x"]
    y = button["y"]
    w = button["w"]
    h = button["h"]

    if active:
        color = (30, 100, 65)
        border = (60, 255, 150)
    elif hover:
        color = (55, 80, 100)
        border = (255, 255, 255)
    else:
        color = (28, 40, 57)
        border = (255, 190, 40)

    rounded_rectangle(frame, x, y, w, h, color, 12)

    rounded_rectangle(
        frame, x, y, w, h, border, 12, 2
    )

    draw_text(
        frame,
        button["name"],
        x + 25,
        y + 41,
        0.7,
        (255, 255, 255),
        2
    )


# =====================================================
# 3D CUBE RENDERING
# =====================================================

def draw_3d_cube(frame, center_x, center_y, size,
                 angle, pitch, color):

    vertices = np.array([
        [-1, -1, -1],
        [ 1, -1, -1],
        [ 1,  1, -1],
        [-1,  1, -1],
        [-1, -1,  1],
        [ 1, -1,  1],
        [ 1,  1,  1],
        [-1,  1,  1]
    ], dtype=float)

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    # Rotation matrices
    rotation_y = np.array([
        [math.cos(angle), 0, math.sin(angle)],
        [0, 1, 0],
        [-math.sin(angle), 0, math.cos(angle)]
    ])

    rotation_x = np.array([
        [1, 0, 0],
        [0, math.cos(pitch), -math.sin(pitch)],
        [0, math.sin(pitch), math.cos(pitch)]
    ])

    rotated = vertices @ rotation_y.T @ rotation_x.T

    projected = []

    for vertex in rotated:

        z = vertex[2] * size + 500

        factor = 650 / z

        px = int(center_x + vertex[0] * size * factor)
        py = int(center_y + vertex[1] * size * factor)

        projected.append((px, py))

    # Draw edges
    for start, end in edges:

        cv2.line(
            frame,
            projected[start],
            projected[end],
            color,
            3,
            cv2.LINE_AA
        )

    # Draw vertices
    for point in projected:

        cv2.circle(
            frame,
            point,
            5,
            (255, 255, 255),
            -1,
            cv2.LINE_AA
        )


# =====================================================
# DRAW SLIDER
# =====================================================

def draw_slider(frame, value):

    x = 70
    y = 540
    width = 190

    draw_text(frame, "OBJECT SIZE", x, y - 25,
              0.55, (255, 255, 255))

    cv2.line(
        frame,
        (x, y),
        (x + width, y),
        (150, 150, 150),
        5
    )

    knob_x = x + int(width * value / 100)

    cv2.line(
        frame,
        (x, y),
        (knob_x, y),
        (60, 255, 150),
        5
    )

    cv2.circle(
        frame,
        (knob_x, y),
        10,
        (255, 255, 255),
        -1
    )

    draw_text(
        frame,
        str(value) + "%",
        x + 65,
        y + 40,
        0.6,
        (60, 255, 150)
    )


# =====================================================
# MAIN LOOP
# =====================================================

print("Starting Hand Tracking AR Interface V2...")
print("Open palm = Toggle menu")
print("Pinch = Select")
print("Fist = Reset")
print("Two hands = Zoom")
print("Press Q to exit")

try:

    while True:

        success, frame = cap.read()

        if not success:
            print("Unable to read camera.")
            break

        frame = cv2.flip(frame, 1)

        frame = cv2.resize(frame, (WIDTH, HEIGHT))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        current_time = time.time()

        hand_list = (
            results.multi_hand_landmarks
            if results.multi_hand_landmarks
            else []
        )

        # ---------------------------------------------
        # BACKGROUND OVERLAY
        # ---------------------------------------------

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (0, 0),
            (WIDTH, 90),
            (12, 20, 34),
            -1
        )

        cv2.addWeighted(
            overlay, 0.85,
            frame, 0.15,
            0, frame
        )

        # ---------------------------------------------
        # HEADER
        # ---------------------------------------------

        draw_text(
            frame,
            "N E X U S   |   A R   S Y S T E M",
            35, 43, 0.85,
            (255, 210, 40), 2
        )

        draw_text(
            frame,
            "HAND CONTROLLED INTERFACE",
            35, 72, 0.42,
            (200, 220, 240), 1
        )

        # Camera status
        cv2.circle(
            frame,
            (1120, 42),
            7,
            (60, 255, 100),
            -1
        )

        draw_text(
            frame,
            "CAMERA ONLINE",
            1140, 48,
            0.45,
            (255, 255, 255),
            1
        )

        # ---------------------------------------------
        # LEFT CONTROL PANEL
        # ---------------------------------------------

        draw_panel(frame, 30, 110, 270, 530)

        draw_text(
            frame,
            "CONTROL CENTER",
            55, 155,
            0.72,
            (255, 210, 40)
        )

        draw_text(
            frame,
            "GESTURE CONTROLS",
            55, 195,
            0.45,
            (180, 210, 240),
            1
        )

        # ---------------------------------------------
        # RIGHT INFORMATION PANEL
        # ---------------------------------------------

        draw_panel(frame, 970, 110, 280, 245)

        draw_text(
            frame,
            "SYSTEM STATUS",
            995, 155,
            0.65,
            (255, 210, 40)
        )

        draw_text(
            frame,
            "Hands detected: " + str(len(hand_list)),
            995, 200, 0.48
        )

        draw_text(
            frame,
            "Menu: " + ("OPEN" if menu_open else "CLOSED"),
            995, 235, 0.48
        )

        draw_text(
            frame,
            "Selected: " + selected_button,
            995, 270, 0.48
        )

        draw_text(
            frame,
            "Zoom: " + str(round(zoom, 2)) + "x",
            995, 305, 0.48
        )

        # ---------------------------------------------
        # GESTURE PROCESSING
        # ---------------------------------------------

        hand_positions = []

        pinch_detected = False
        fist_detected = False

        for hand_index, hand in enumerate(hand_list):

            landmarks = hand.landmark

            # Draw hand skeleton
            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            # Index fingertip
            index = landmarks[8]

            ix = int(index.x * WIDTH)
            iy = int(index.y * HEIGHT)

            # Thumb tip
            thumb = landmarks[4]

            tx = int(thumb.x * WIDTH)
            ty = int(thumb.y * HEIGHT)

            # Wrist position for two-hand zoom
            wrist = landmarks[0]

            wx = int(wrist.x * WIDTH)
            wy = int(wrist.y * HEIGHT)

            hand_positions.append((wx, wy))

            # Pinch detection
            pinch_distance = distance(
                thumb, index
            )

            pinch = pinch_distance < (
                PINCH_THRESHOLD * WIDTH
            )

            # Finger cursor for first detected hand
            if hand_index == 0:

                target_x = ix
                target_y = iy

                smooth_x += int(
                    (target_x - smooth_x) * 0.35
                )

                smooth_y += int(
                    (target_y - smooth_y) * 0.35
                )

                cursor_x = smooth_x
                cursor_y = smooth_y

                pinch_detected = pinch

                # Thumb-index connection
                cv2.line(
                    frame,
                    (tx, ty),
                    (ix, iy),
                    (255, 210, 40),
                    2
                )

                cursor_color = (
                    (60, 255, 100)
                    if pinch
                    else (255, 210, 40)
                )

                cv2.circle(
                    frame,
                    (cursor_x, cursor_y),
                    14,
                    cursor_color,
                    2
                )

                cv2.circle(
                    frame,
                    (cursor_x, cursor_y),
                    4,
                    cursor_color,
                    -1
                )

            # -----------------------------------------
            # OPEN PALM MENU GESTURE
            # -----------------------------------------

            if (
                is_open_palm(hand)
                and current_time - last_gesture > GESTURE_DELAY
            ):

                menu_open = not menu_open
                last_gesture = current_time

            # -----------------------------------------
            # FIST RESET GESTURE
            # -----------------------------------------

            if is_fist(hand):

                fist_detected = True

        # Reset cube when making a fist
        if (
            fist_detected
            and not previous_fist
        ):

            zoom = 1.0
            cube_rotation = 0.0
            cube_pitch = 0.25
            slider_value = 50

        previous_fist = fist_detected

        # ---------------------------------------------
        # TWO-HAND ZOOM
        # ---------------------------------------------

        if len(hand_positions) == 2:

            p1 = hand_positions[0]
            p2 = hand_positions[1]

            current_distance = math.dist(p1, p2)

            if two_hand_distance is None:
                two_hand_distance = current_distance

            else:

                ratio = (
                    current_distance / two_hand_distance
                )

                zoom = max(
                    0.55,
                    min(2.0, ratio)
                )

            draw_text(
                frame,
                "TWO HAND ZOOM ACTIVE",
                440, 125,
                0.55,
                (60, 255, 150)
            )

        else:

            two_hand_distance = None

        # ---------------------------------------------
        # MENU BUTTONS
        # ---------------------------------------------

        if menu_open:

            for button in buttons:

                hover = inside_button(
                    cursor_x,
                    cursor_y,
                    button
                )

                active = (
                    selected_button == button["name"]
                )

                draw_button(
                    frame,
                    button,
                    hover,
                    active
                )

                # Pinch click - only on pinch start
                if (
                    hover
                    and pinch_detected
                    and not previous_pinch
                    and current_time - last_click > CLICK_DELAY
                ):

                    selected_button = button["name"]

                    last_click = current_time

                    if button["name"] == "COLOR":
                        color_index = (
                            color_index + 1
                        ) % len(COLORS)

                    elif button["name"] == "RESET":
                        zoom = 1.0
                        slider_value = 50
                        cube_rotation = 0.0
                        cube_pitch = 0.25

                    print(
                        "Selected:",
                        selected_button
                    )

            # Slider
            draw_slider(frame, slider_value)

            # Slider pinch interaction
            if (
                pinch_detected
                and 70 <= cursor_x <= 260
                and 510 <= cursor_y <= 570
            ):

                slider_value = int(
                    (cursor_x - 70) / 190 * 100
                )

                slider_value = max(
                    0,
                    min(100, slider_value)
                )

        previous_pinch = pinch_detected

        # ---------------------------------------------
        # CUBE ROTATION
        # ---------------------------------------------

        if hand_list:

            cube_rotation = (
                (cursor_x / WIDTH - 0.5) * 3.0
            )

            cube_pitch = (
                (cursor_y / HEIGHT - 0.5) * 1.3
            )

        else:

            auto_rotation += 0.008
            cube_rotation = auto_rotation

        # Slider also influences object size
        slider_zoom = 0.7 + (
            slider_value / 100 * 0.8
        )

        final_zoom = zoom * slider_zoom

        cube_size = int(
            100 * final_zoom
        )

        cube_size = max(
            40,
            min(260, cube_size)
        )

        # ---------------------------------------------
        # 3D OBJECT AREA
        # ---------------------------------------------

        draw_panel(
            frame,
            330, 165,
            610, 540
        )

        draw_text(
            frame,
            "3D INTERACTIVE OBJECT",
            355, 205,
            0.7,
            (255, 210, 40)
        )

        draw_text(
            frame,
            "MOVE YOUR INDEX FINGER TO ROTATE",
            355, 235,
            0.4,
            (190, 210, 230),
            1
        )

        object_color = COLORS[color_index]

        draw_3d_cube(
            frame,
            635,
            440,
            cube_size,
            cube_rotation,
            cube_pitch,
            object_color
        )

        # Object label
        draw_text(
            frame,
            "HOLOGRAPHIC CUBE",
            515, 635,
            0.6,
            object_color
        )

        # ---------------------------------------------
        # MENU CLOSED INDICATOR
        # ---------------------------------------------

        if not menu_open:

            draw_panel(
                frame,
                30, 110,
                270, 150
            )

            draw_text(
                frame,
                "MENU CLOSED",
                55, 165,
                0.75,
                (255, 210, 40)
            )

            draw_text(
                frame,
                "Show open palm to reopen",
                55, 205,
                0.42
            )

        # ---------------------------------------------
        # FOOTER
        # ---------------------------------------------

        cv2.line(
            frame,
            (30, 745),
            (1250, 745),
            (255, 190, 40),
            1
        )

        draw_text(
            frame,
            "OPEN PALM: MENU",
            40, 780,
            0.4,
            (255, 255, 255),
            1
        )

        draw_text(
            frame,
            "PINCH: SELECT",
            300, 780,
            0.4,
            (255, 255, 255),
            1
        )

        draw_text(
            frame,
            "TWO HANDS: ZOOM",
            530, 780,
            0.4,
            (255, 255, 255),
            1
        )

        draw_text(
            frame,
            "FIST: RESET",
            790, 780,
            0.4,
            (255, 255, 255),
            1
        )

        draw_text(
            frame,
            "Q: EXIT",
            1080, 780,
            0.4,
            (255, 255, 255),
            1
        )

        # ---------------------------------------------
        # DISPLAY WINDOW
        # ---------------------------------------------

        cv2.imshow(
            WINDOW_NAME,
            frame
        )

        # Exit using Q
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

    print("AR Interface closed successfully.")
