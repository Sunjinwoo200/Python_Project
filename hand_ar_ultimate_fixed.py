
"""NEXUS Hand-Tracking AR UI - Complete Edition
Python 3.10.9
Required: OpenCV, MediaPipe, NumPy
Optional: SpeechRecognition, PyAudio
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time
import threading

# ============================================================
# CONFIGURATION
# ============================================================

WIDTH = 1280
HEIGHT = 800
WINDOW_NAME = "NEXUS - Hand Tracking AR Ultimate"
CAMERA_INDEX = 0

PINCH_THRESHOLD = 0.045
CLICK_COOLDOWN = 0.55
GESTURE_COOLDOWN = 1.0
CURSOR_SMOOTHING = 0.32

# ============================================================
# THEMES
# ============================================================

THEMES = [
    {
        "name": "CYAN",
        "accent": (255, 210, 50),
        "object": (255, 210, 50),
        "panel": (19, 29, 44),
        "text": (245, 250, 255),
    },
    {
        "name": "MAGENTA",
        "accent": (220, 80, 255),
        "object": (220, 80, 255),
        "panel": (35, 20, 42),
        "text": (255, 245, 255),
    },
    {
        "name": "GREEN",
        "accent": (70, 255, 150),
        "object": (70, 255, 150),
        "panel": (17, 36, 31),
        "text": (240, 255, 245),
    },
    {
        "name": "AMBER",
        "accent": (50, 170, 255),
        "object": (50, 170, 255),
        "panel": (39, 30, 18),
        "text": (255, 250, 235),
    },
]

theme_index = 0

# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hand_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.70,
    min_tracking_confidence=0.70,
)

# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not camera.isOpened():
    camera.release()
    camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    hand_detector.close()
    raise RuntimeError(
        "Cannot open webcam. Check Windows camera permissions "
        "or change CAMERA_INDEX."
    )

camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, WIDTH, HEIGHT)

# ============================================================
# APPLICATION STATE
# ============================================================

menu_open = True
selected_object = "CUBE"
object_visible = True
selected_action = "READY"

object_x = 635
object_y = 430
object_scale = 1.0
slider_value = 50

rotation_x = 0.25
rotation_y = 0.40

cursor_x = WIDTH // 2
cursor_y = HEIGHT // 2
smooth_x = float(cursor_x)
smooth_y = float(cursor_y)

last_click_time = 0.0
last_gesture_time = 0.0

previous_pinch = False
previous_open_palm = False
previous_fist = False

is_grabbing = False
grab_offset_x = 0
grab_offset_y = 0

previous_two_hand_distance = None
two_hand_start_scale = 1.0

voice_enabled = False
voice_status = "VOICE OFF"
voice_command = None
voice_lock = threading.Lock()

# ============================================================
# UI LAYOUT
# ============================================================

CONTROL_BUTTONS = [
    ("CUBE", (55, 205, 220, 48)),
    ("SPHERE", (55, 258, 220, 48)),
    ("PYRAMID", (55, 311, 220, 48)),
    ("CHANGE THEME", (55, 364, 220, 48)),
    ("RESET OBJECT", (55, 417, 220, 48)),
    ("SHOW / HIDE 3D", (55, 470, 220, 48)),
]

SLIDER_RECT = (65, 575, 210, 48)

# ============================================================
# GENERAL FUNCTIONS
# ============================================================

def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def get_theme():
    return THEMES[theme_index]


def landmark_distance(point_a, point_b):
    return math.hypot(
        point_a.x - point_b.x,
        point_a.y - point_b.y
    )


def is_inside(x, y, rect):
    rx, ry, rw, rh = rect

    return (
        rx <= x <= rx + rw
        and ry <= y <= ry + rh
    )


def extended_fingers(hand):
    lm = hand.landmark

    return [
        lm[8].y < lm[6].y,
        lm[12].y < lm[10].y,
        lm[16].y < lm[14].y,
        lm[20].y < lm[18].y,
    ]


def is_open_palm(hand):
    return sum(extended_fingers(hand)) >= 4


def is_fist(hand):
    return sum(extended_fingers(hand)) == 0


# ============================================================
# UI DRAWING FUNCTIONS
# ============================================================

def draw_text(
    image,
    text,
    x,
    y,
    scale=0.5,
    color=None,
    thickness=1
):

    if color is None:
        color = get_theme()["text"]

    cv2.putText(
        image,
        str(text),
        (int(x), int(y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_panel(image, x, y, width, height, alpha=0.86):

    overlay = image.copy()

    cv2.rectangle(
        overlay,
        (x, y),
        (x + width, y + height),
        get_theme()["panel"],
        -1,
    )

    cv2.addWeighted(
        overlay,
        alpha,
        image,
        1.0 - alpha,
        0,
        image,
    )

    cv2.rectangle(
        image,
        (x, y),
        (x + width, y + height),
        get_theme()["accent"],
        1,
        cv2.LINE_AA,
    )


def draw_button(image, rect, label, hover=False, active=False):

    x, y, width, height = rect

    if active:
        fill_color = (35, 85, 60)
        border_color = (70, 255, 145)

    elif hover:
        fill_color = (55, 70, 85)
        border_color = (245, 245, 245)

    else:
        fill_color = (28, 40, 57)
        border_color = get_theme()["accent"]

    cv2.rectangle(
        image,
        (x, y),
        (x + width, y + height),
        fill_color,
        -1,
    )

    cv2.rectangle(
        image,
        (x, y),
        (x + width, y + height),
        border_color,
        2,
    )

    draw_text(
        image,
        label,
        x + 13,
        y + int(height * 0.63),
        0.46,
        get_theme()["text"],
        1,
    )


def draw_slider(image, value):

    x, y, width, _ = SLIDER_RECT
    accent = get_theme()["accent"]

    draw_text(
        image,
        "OBJECT SCALE",
        x,
        y - 13,
        0.42,
    )

    cv2.line(
        image,
        (x, y + 15),
        (x + width, y + 15),
        (130, 145, 160),
        5,
    )

    knob_x = x + int(width * value / 100)

    cv2.line(
        image,
        (x, y + 15),
        (knob_x, y + 15),
        accent,
        5,
    )

    cv2.circle(
        image,
        (knob_x, y + 15),
        10,
        (255, 255, 255),
        -1,
    )

    draw_text(
        image,
        f"{value}%",
        x + 80,
        y + 43,
        0.38,
        accent,
    )


# ============================================================
# 3D WIREFRAME RENDERER
# ============================================================

def rotate_3d_points(points, angle_y, angle_x):

    cy, sy = math.cos(angle_y), math.sin(angle_y)
    cx, sx = math.cos(angle_x), math.sin(angle_x)

    rotate_y = np.array([
        [cy, 0, sy],
        [0, 1, 0],
        [-sy, 0, cy],
    ], dtype=float)

    rotate_x = np.array([
        [1, 0, 0],
        [0, cx, -sx],
        [0, sx, cx],
    ], dtype=float)

    return points @ rotate_y.T @ rotate_x.T


def project_3d_points(points, center, size):

    projected = []

    for point in points:

        depth = point[2] + 4.5
        factor = 3.0 / max(0.5, depth)

        px = int(center[0] + point[0] * size * factor)
        py = int(center[1] + point[1] * size * factor)

        projected.append((px, py))

    return projected


def get_object_mesh(object_name):

    if object_name == "CUBE":

        vertices = np.array([
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ], dtype=float)

        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]

        return vertices, edges

    if object_name == "PYRAMID":

        vertices = np.array([
            [-1, -0.8, -1],
            [1, -0.8, -1],
            [1, -0.8, 1],
            [-1, -0.8, 1],
            [0, 1.2, 0],
        ], dtype=float)

        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (0, 4), (1, 4), (2, 4), (3, 4),
        ]

        return vertices, edges

    # SPHERE

    vertices = []
    edges = []

    rings = 8
    segments = 20

    for ring in range(1, rings):

        phi = math.pi * ring / rings
        ring_start = len(vertices)

        for segment in range(segments):

            theta = 2 * math.pi * segment / segments

            vertices.append([
                math.sin(phi) * math.cos(theta),
                math.cos(phi),
                math.sin(phi) * math.sin(theta),
            ])

        for segment in range(segments):

            edges.append((
                ring_start + segment,
                ring_start + (segment + 1) % segments,
            ))

    for segment in range(0, segments, 2):

        meridian = []
        theta = 2 * math.pi * segment / segments

        for ring in range(1, rings):

            phi = math.pi * ring / rings

            meridian.append(len(vertices))

            vertices.append([
                math.sin(phi) * math.cos(theta),
                math.cos(phi),
                math.sin(phi) * math.sin(theta),
            ])

        for index in range(len(meridian) - 1):

            edges.append((
                meridian[index],
                meridian[index + 1],
            ))

    return np.array(vertices, dtype=float), edges


def draw_3d_object(
    image,
    center,
    size,
    angle_y,
    angle_x,
    object_name,
    color
):

    vertices, edges = get_object_mesh(object_name)

    rotated = rotate_3d_points(
        vertices,
        angle_y,
        angle_x
    )

    points_2d = project_3d_points(
        rotated,
        center,
        size
    )

    for start, end in edges:

        cv2.line(
            image,
            points_2d[start],
            points_2d[end],
            color,
            2,
            cv2.LINE_AA,
        )

    step = max(1, len(points_2d) // 16)

    for point in points_2d[::step]:

        cv2.circle(
            image,
            point,
            3,
            (245, 250, 255),
            -1,
            cv2.LINE_AA,
        )


# ============================================================
# OPTIONAL VOICE RECOGNITION
# ============================================================

def start_voice_recognition():

    global voice_enabled
    global voice_status
    global voice_command

    try:

        import speech_recognition as sr

        recognizer = sr.Recognizer()
        microphone = sr.Microphone()

        voice_status = "VOICE READY"
        voice_enabled = True

        def callback(recognizer_object, audio_data):

            global voice_command

            try:

                recognized = recognizer_object.recognize_google(
                    audio_data
                ).lower()

                with voice_lock:
                    voice_command = recognized

                print("Voice command:", recognized)

            except Exception:
                pass

        recognizer.listen_in_background(
            microphone,
            callback,
            phrase_time_limit=3,
        )

    except Exception as error:

        voice_status = "VOICE UNAVAILABLE"
        voice_enabled = False

        print("Voice recognition could not start:", error)

        print(
            "Optional installation: "
            "python -m pip install SpeechRecognition PyAudio"
        )


def process_voice_command():

    global voice_command
    global selected_object
    global object_visible
    global menu_open
    global slider_value
    global theme_index
    global selected_action
    global object_x
    global object_y
    global object_scale
    global rotation_x
    global rotation_y

    with voice_lock:

        command = voice_command
        voice_command = None

    if not command:
        return

    if "cube" in command:

        selected_object = "CUBE"
        object_visible = True
        selected_action = "VOICE: CUBE"

    elif "sphere" in command:

        selected_object = "SPHERE"
        object_visible = True
        selected_action = "VOICE: SPHERE"

    elif "pyramid" in command:

        selected_object = "PYRAMID"
        object_visible = True
        selected_action = "VOICE: PYRAMID"

    elif "menu" in command:

        menu_open = not menu_open
        selected_action = "VOICE: MENU"

    elif "hide" in command:

        object_visible = False
        selected_action = "VOICE: HIDE"

    elif "show" in command:

        object_visible = True
        selected_action = "VOICE: SHOW"

    elif "reset" in command:

        object_x, object_y = 635, 430
        object_scale = 1.0
        slider_value = 50

        rotation_x = 0.25
        rotation_y = 0.40

        selected_action = "VOICE: RESET"

    elif "color" in command or "theme" in command:

        theme_index = (theme_index + 1) % len(THEMES)
        selected_action = "VOICE: THEME"

    elif "bigger" in command or "zoom in" in command:

        object_scale = clamp(
            object_scale + 0.15,
            0.45,
            2.2
        )

        slider_value = int(
            clamp(
                (object_scale - 0.45) / 1.75 * 100,
                0,
                100
            )
        )

    elif "smaller" in command or "zoom out" in command:

        object_scale = clamp(
            object_scale - 0.15,
            0.45,
            2.2
        )

        slider_value = int(
            clamp(
                (object_scale - 0.45) / 1.75 * 100,
                0,
                100
            )
        )


# ============================================================
# RESET FUNCTION
# ============================================================

def reset_object():

    global object_x
    global object_y
    global object_scale
    global slider_value
    global rotation_x
    global rotation_y

    object_x = 635
    object_y = 430

    object_scale = 1.0
    slider_value = 50

    rotation_x = 0.25
    rotation_y = 0.40


# ============================================================
# MAIN APPLICATION LOOP
# ============================================================

print("\nNEXUS AR Ultimate started.")
print("Pinch: select/grab | Open palm: menu | Fist: reset")
print("Two hands: zoom | Q: quit | M: menu | 1/2/3: object")
print("G: theme | R: reset | V: optional voice recognition")

try:

    while True:

        success, frame = camera.read()

        if not success:

            print("Could not read a frame from the webcam.")
            break

        # Mirror webcam image.

        frame = cv2.flip(frame, 1)

        frame = cv2.resize(
            frame,
            (WIDTH, HEIGHT)
        )

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        result = hand_detector.process(rgb_frame)

        now = time.time()

        hands_found = result.multi_hand_landmarks or []

        accent = get_theme()["accent"]

        process_voice_command()

        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------

        header_overlay = frame.copy()

        cv2.rectangle(
            header_overlay,
            (0, 0),
            (WIDTH, 90),
            (10, 17, 29),
            -1
        )

        cv2.addWeighted(
            header_overlay,
            0.88,
            frame,
            0.12,
            0,
            frame
        )

        draw_text(
            frame,
            "N E X U S  /  AR CONTROL SYSTEM",
            32, 39, 0.78, accent, 2
        )

        draw_text(
            frame,
            "HAND TRACKING | SPATIAL UI | 3D OBJECT LAB",
            34, 68, 0.38,
            (195, 215, 235), 1
        )

        cv2.circle(
            frame,
            (1100, 38),
            6,
            (65, 245, 120),
            -1
        )

        draw_text(
            frame,
            "CAMERA ONLINE",
            1115, 44, 0.40
        )

        # ----------------------------------------------------
        # INTERFACE PANELS
        # ----------------------------------------------------

        draw_panel(frame, 30, 110, 270, 570)
        draw_panel(frame, 320, 110, 640, 570)
        draw_panel(frame, 980, 110, 270, 300)

        draw_text(
            frame,
            "CONTROL CENTER",
            52, 153, 0.62, accent, 2
        )

        draw_text(
            frame,
            "3D OBJECT WORKSPACE",
            345, 153, 0.62, accent, 2
        )

        draw_text(
            frame,
            "SYSTEM MONITOR",
            1002, 153, 0.58, accent, 2
        )

        # ----------------------------------------------------
        # HAND DETECTION
        # ----------------------------------------------------

        pinch_now = False
        fist_now = False
        open_palm_now = False

        fingertip_positions = []

        for hand_index, hand in enumerate(hands_found):

            landmarks = hand.landmark

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(
                    color=accent,
                    thickness=2,
                    circle_radius=2
                ),
                mp_draw.DrawingSpec(
                    color=(230, 240, 255),
                    thickness=2
                ),
            )

            index_tip = landmarks[8]
            thumb_tip = landmarks[4]

            index_x = int(index_tip.x * WIDTH)
            index_y = int(index_tip.y * HEIGHT)

            fingertip_positions.append(
                (index_x, index_y)
            )

            if hand_index == 0:

                smooth_x += (
                    index_x - smooth_x
                ) * CURSOR_SMOOTHING

                smooth_y += (
                    index_y - smooth_y
                ) * CURSOR_SMOOTHING

                cursor_x = int(smooth_x)
                cursor_y = int(smooth_y)

                pinch_now = (
                    landmark_distance(
                        index_tip,
                        thumb_tip
                    ) < PINCH_THRESHOLD
                )

                fist_now = is_fist(hand)
                open_palm_now = is_open_palm(hand)

                thumb_x = int(thumb_tip.x * WIDTH)
                thumb_y = int(thumb_tip.y * HEIGHT)

                cv2.line(
                    frame,
                    (thumb_x, thumb_y),
                    (index_x, index_y),
                    accent,
                    2
                )

                cursor_color = (
                    (70, 255, 150)
                    if pinch_now
                    else accent
                )

                cv2.circle(
                    frame,
                    (cursor_x, cursor_y),
                    16,
                    cursor_color,
                    2
                )

                cv2.circle(
                    frame,
                    (cursor_x, cursor_y),
                    4,
                    (255, 255, 255),
                    -1
                )

        # ----------------------------------------------------
        # OPEN PALM MENU GESTURE
        # ----------------------------------------------------

        if (
            open_palm_now
            and not previous_open_palm
            and now - last_gesture_time > GESTURE_COOLDOWN
        ):

            menu_open = not menu_open

            last_gesture_time = now

            selected_action = "MENU TOGGLED"

        # ----------------------------------------------------
        # FIST RESET
        # ----------------------------------------------------

        if fist_now and not previous_fist:

            reset_object()

            selected_action = "OBJECT RESET"

        previous_open_palm = open_palm_now
        previous_fist = fist_now

        # ----------------------------------------------------
        # TWO-HAND ZOOM
        # ----------------------------------------------------

        if len(fingertip_positions) >= 2:

            current_distance = math.dist(
                fingertip_positions[0],
                fingertip_positions[1]
            )

            if previous_two_hand_distance is None:

                previous_two_hand_distance = max(
                    1.0,
                    current_distance
                )

                two_hand_start_scale = object_scale

            else:

                ratio = (
                    current_distance /
                    max(1.0, previous_two_hand_distance)
                )

                object_scale = clamp(
                    two_hand_start_scale * ratio,
                    0.45,
                    2.2
                )

                slider_value = int(
                    clamp(
                        (object_scale - 0.45) / 1.75 * 100,
                        0,
                        100
                    )
                )

            cv2.line(
                frame,
                fingertip_positions[0],
                fingertip_positions[1],
                accent,
                2
            )

            draw_text(
                frame,
                "TWO-HAND ZOOM ACTIVE",
                700, 190, 0.42,
                (70, 255, 150), 1
            )

        else:

            previous_two_hand_distance = None
            two_hand_start_scale = object_scale

        # ----------------------------------------------------
        # PINCH AND DRAG OBJECT
        # ----------------------------------------------------

        object_radius = max(
            85,
            int(115 * object_scale)
        )

        cursor_to_object = math.dist(
            (cursor_x, cursor_y),
            (object_x, object_y)
        )

        if pinch_now and len(hands_found) == 1:

            if (
                not is_grabbing
                and cursor_to_object <= object_radius
            ):

                is_grabbing = True

                grab_offset_x = object_x - cursor_x
                grab_offset_y = object_y - cursor_y

            if is_grabbing:

                object_x = int(
                    clamp(
                        cursor_x + grab_offset_x,
                        365,
                        915
                    )
                )

                object_y = int(
                    clamp(
                        cursor_y + grab_offset_y,
                        225,
                        615
                    )
                )

                selected_action = "OBJECT GRABBED"

        else:

            is_grabbing = False

        # ----------------------------------------------------
        # OBJECT ROTATION
        # ----------------------------------------------------

        if hands_found and not is_grabbing:

            rotation_y = (
                cursor_x / WIDTH - 0.5
            ) * 3.0

            rotation_x = (
                cursor_y / HEIGHT - 0.5
            ) * 2.0

        elif not hands_found:

            rotation_y += 0.006

        # ----------------------------------------------------
        # DRAW CONTROL MENU
        # ----------------------------------------------------

        if menu_open:

            for label, rect in CONTROL_BUTTONS:

                hover = is_inside(
                    cursor_x,
                    cursor_y,
                    rect
                )

                active = (
                    label == selected_object
                    or (
                        label == "SHOW / HIDE 3D"
                        and object_visible
                    )
                )

                draw_button(
                    frame,
                    rect,
                    label,
                    hover,
                    active
                )

                # PINCH TO CLICK

                if (
                    hover
                    and pinch_now
                    and not previous_pinch
                    and now - last_click_time > CLICK_COOLDOWN
                ):

                    last_click_time = now
                    selected_action = label

                    if label in (
                        "CUBE",
                        "SPHERE",
                        "PYRAMID"
                    ):

                        selected_object = label
                        object_visible = True

                    elif label == "CHANGE THEME":

                        theme_index = (
                            theme_index + 1
                        ) % len(THEMES)

                    elif label == "RESET OBJECT":

                        reset_object()

                    elif label == "SHOW / HIDE 3D":

                        object_visible = not object_visible

            # SLIDER

            draw_slider(
                frame,
                slider_value
            )

            if (
                pinch_now
                and is_inside(
                    cursor_x,
                    cursor_y,
                    SLIDER_RECT
                )
            ):

                slider_value = int(
                    clamp(
                        (
                            cursor_x - SLIDER_RECT[0]
                        ) / SLIDER_RECT[2] * 100,
                        0,
                        100
                    )
                )

                object_scale = (
                    0.45 + slider_value / 100 * 1.75
                )

                two_hand_start_scale = object_scale

        previous_pinch = pinch_now

        # ----------------------------------------------------
        # 3D OBJECT WORKSPACE
        # ----------------------------------------------------

        draw_text(
            frame,
            "PINCH NEAR THE OBJECT AND DRAG TO MOVE",
            345, 185, 0.39,
            (190, 215, 235), 1
        )

        if object_visible:

            render_size = int(
                clamp(
                    72 * object_scale,
                    35,
                    190
                )
            )

            draw_3d_object(
                frame,
                (object_x, object_y),
                render_size,
                rotation_y,
                rotation_x,
                selected_object,
                get_theme()["object"]
            )

            draw_text(
                frame,
                f"{selected_object} / 3D MODEL",
                345, 645, 0.48,
                get_theme()["object"], 1
            )

        else:

            draw_text(
                frame,
                "3D OBJECT HIDDEN",
                505, 430, 0.65,
                (150, 165, 180), 1
            )

        # ----------------------------------------------------
        # SYSTEM MONITOR
        # ----------------------------------------------------

        draw_text(
            frame,
            f"Hands detected: {len(hands_found)}",
            1002, 195, 0.43
        )

        draw_text(
            frame,
            f"Menu: {'OPEN' if menu_open else 'CLOSED'}",
            1002, 230, 0.43
        )

        draw_text(
            frame,
            f"Object: {selected_object}",
            1002, 265, 0.43
        )

        draw_text(
            frame,
            f"Scale: {object_scale:.2f}x",
            1002, 300, 0.43
        )

        draw_text(
            frame,
            f"Theme: {get_theme()['name']}",
            1002, 335, 0.43
        )

        draw_text(
            frame,
            f"Voice: {voice_status}",
            1002, 370, 0.39,
            (70, 255, 150)
            if voice_enabled
            else (170, 180, 195)
        )

        # ----------------------------------------------------
        # ACTION PANEL
        # ----------------------------------------------------

        draw_panel(
            frame,
            980, 430,
            270, 250
        )

        draw_text(
            frame,
            "CURRENT ACTION",
            1002, 470, 0.52, accent, 1
        )

        draw_text(
            frame,
            selected_action[:25],
            1002, 510, 0.44
        )

        draw_text(
            frame,
            "GESTURE GUIDE",
            1002, 555, 0.48, accent, 1
        )

        draw_text(
            frame,
            "Pinch: select / grab",
            1002, 585, 0.36
        )

        draw_text(
            frame,
            "Open palm: menu",
            1002, 610, 0.36
        )

        draw_text(
            frame,
            "Fist: reset",
            1002, 635, 0.36
        )

        draw_text(
            frame,
            "Two hands: zoom",
            1002, 660, 0.36
        )

        # ----------------------------------------------------
        # FOOTER
        # ----------------------------------------------------

        cv2.line(
            frame,
            (30, 735),
            (1250, 735),
            accent,
            1
        )

        draw_text(
            frame,
            "PINCH SELECT | OPEN PALM MENU | FIST RESET | TWO HANDS ZOOM",
            35, 765, 0.40,
            get_theme()["text"], 1
        )

        draw_text(
            frame,
            "Q: EXIT | M: MENU | 1/2/3: OBJECT | G: THEME | R: RESET | V: VOICE",
            35, 790, 0.31,
            (190, 205, 220), 1
        )

        # ----------------------------------------------------
        # DISPLAY WINDOW
        # ----------------------------------------------------

        cv2.imshow(
            WINDOW_NAME,
            frame
        )

        # ----------------------------------------------------
        # KEYBOARD CONTROLS
        # ----------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("m"):
            menu_open = not menu_open

        elif key == ord("1"):
            selected_object = "CUBE"
            object_visible = True

        elif key == ord("2"):
            selected_object = "SPHERE"
            object_visible = True

        elif key == ord("3"):
            selected_object = "PYRAMID"
            object_visible = True

        elif key == ord("g"):
            theme_index = (
                theme_index + 1
            ) % len(THEMES)

        elif key == ord("r"):
            reset_object()

        elif key == ord("v") and not voice_enabled:

            threading.Thread(
                target=start_voice_recognition,
                daemon=True
            ).start()

finally:

    camera.release()
    hand_detector.close()
    cv2.destroyAllWindows()

    print("NEXUS AR Interface closed.")
