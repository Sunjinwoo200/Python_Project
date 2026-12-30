import cv2
import mediapipe as mp
import math
import time

# ==========================================
# HAND TRACKING AR USER INTERFACE
# ==========================================

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Open webcam
cap = cv2.VideoCapture(0)

# ==========================================
# BUTTON DATA
# ==========================================

buttons = [
    {"name": "MUSIC", "x": 40, "y": 120, "w": 200, "h": 60},
    {"name": "LIGHTS", "x": 40, "y": 200, "w": 200, "h": 60},
    {"name": "SETTINGS", "x": 40, "y": 280, "w": 200, "h": 60}
]

# Slider data
slider_x = 350
slider_y = 180
slider_width = 250
slider_value = 50

# Application state
selected_button = "NONE"
last_click_time = 0
click_delay = 0.7

# Cursor smoothing
smooth_x = 0
smooth_y = 0
smooth_factor = 0.3


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_distance(x1, y1, x2, y2):
    """Calculate distance between two points."""
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def is_inside(x, y, button):
    """Check whether cursor is inside a button."""
    return (
        button["x"] < x < button["x"] + button["w"]
        and button["y"] < y < button["y"] + button["h"]
    )


def draw_button(frame, button, hover, selected):
    """Draw a futuristic UI button."""

    x = button["x"]
    y = button["y"]
    w = button["w"]
    h = button["h"]

    # Different appearance for hover/selected states
    if selected:
        border = (0, 255, 0)
        text_color = (0, 255, 0)
    elif hover:
        border = (255, 255, 255)
        text_color = (255, 255, 255)
    else:
        border = (255, 150, 0)
        text_color = (255, 150, 0)

    # Button background
    cv2.rectangle(frame, (x, y), (x + w, y + h), (30, 30, 30), -1)

    # Button border
    cv2.rectangle(frame, (x, y), (x + w, y + h), border, 2)

    # Button text
    cv2.putText(
        frame,
        button["name"],
        (x + 20, y + 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        text_color,
        2
    )


def draw_slider(frame, value):
    """Draw a virtual AR slider."""

    global slider_x, slider_y, slider_width

    # Slider label
    cv2.putText(
        frame,
        "CONTROL",
        (slider_x, slider_y - 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # Slider line
    cv2.line(
        frame,
        (slider_x, slider_y),
        (slider_x + slider_width, slider_y),
        (180, 180, 180),
        5
    )

    # Calculate slider position
    knob_x = slider_x + int((value / 100) * slider_width)

    # Active slider line
    cv2.line(
        frame,
        (slider_x, slider_y),
        (knob_x, slider_y),
        (0, 255, 0),
        5
    )

    # Slider knob
    cv2.circle(
        frame,
        (knob_x, slider_y),
        12,
        (255, 255, 255),
        -1
    )

    # Display value
    cv2.putText(
        frame,
        f"{value}%",
        (slider_x + 80, slider_y + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )


# ==========================================
# MAIN PROGRAM LOOP
# ==========================================

while True:

    success, frame = cap.read()

    if not success:
        print("Error: Camera not found.")
        break

    # Mirror image
    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    # Convert BGR to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hand
    results = hands.process(rgb_frame)

    # --------------------------------------
    # DRAW USER INTERFACE
    # --------------------------------------

    cv2.putText(
        frame,
        "HAND TRACKING AR INTERFACE",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # Default cursor position
    cursor_x = -100
    cursor_y = -100

    # --------------------------------------
    # HAND DETECTION
    # --------------------------------------

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # ----------------------------------
            # GET INDEX FINGER POSITION
            # Landmark 8 = Index fingertip
            # ----------------------------------

            index_tip = hand_landmarks.landmark[8]

            index_x = int(index_tip.x * width)
            index_y = int(index_tip.y * height)

            # ----------------------------------
            # GET THUMB POSITION
            # Landmark 4 = Thumb tip
            # ----------------------------------

            thumb_tip = hand_landmarks.landmark[4]

            thumb_x = int(thumb_tip.x * width)
            thumb_y = int(thumb_tip.y * height)

            # ----------------------------------
            # SMOOTH CURSOR MOVEMENT
            # ----------------------------------

            if smooth_x == 0 and smooth_y == 0:
                smooth_x = index_x
                smooth_y = index_y

            smooth_x = int(
                smooth_x + (index_x - smooth_x) * smooth_factor
            )

            smooth_y = int(
                smooth_y + (index_y - smooth_y) * smooth_factor
            )

            cursor_x = smooth_x
            cursor_y = smooth_y

            # ----------------------------------
            # PINCH DETECTION
            # ----------------------------------

            distance = get_distance(
                thumb_x,
                thumb_y,
                index_x,
                index_y
            )

            pinch = distance < 45

            # Draw line between thumb and finger
            cv2.line(
                frame,
                (thumb_x, thumb_y),
                (index_x, index_y),
                (255, 255, 255),
                2
            )

            # Draw cursor
            if pinch:
                cursor_color = (0, 255, 0)
            else:
                cursor_color = (0, 255, 255)

            cv2.circle(
                frame,
                (cursor_x, cursor_y),
                12,
                cursor_color,
                -1
            )

            # ----------------------------------
            # BUTTON INTERACTION
            # ----------------------------------

            for button in buttons:

                hover = is_inside(
                    cursor_x,
                    cursor_y,
                    button
                )

                selected = (
                    selected_button == button["name"]
                )

                draw_button(
                    frame,
                    button,
                    hover,
                    selected
                )

                # Click button with pinch
                current_time = time.time()

                if (
                    hover
                    and pinch
                    and current_time - last_click_time > click_delay
                ):

                    selected_button = button["name"]
                    last_click_time = current_time

                    print(
                        f"{button['name']} selected!"
                    )

            # ----------------------------------
            # SLIDER INTERACTION
            # ----------------------------------

            slider_area_top = slider_y - 30
            slider_area_bottom = slider_y + 30

            if (
                slider_x <= cursor_x <= slider_x + slider_width
                and slider_area_top <= cursor_y <= slider_area_bottom
                and pinch
            ):

                slider_value = int(
                    (cursor_x - slider_x)
                    / slider_width
                    * 100
                )

                # Keep value between 0 and 100
                slider_value = max(
                    0,
                    min(100, slider_value)
                )

    else:
        # Draw buttons when no hand is visible
        for button in buttons:
            selected = selected_button == button["name"]

            draw_button(
                frame,
                button,
                False,
                selected
            )

    # --------------------------------------
    # DRAW SLIDER
    # --------------------------------------

    draw_slider(frame, slider_value)

    # --------------------------------------
    # DISPLAY STATUS
    # --------------------------------------

    cv2.putText(
        frame,
        f"SELECTED: {selected_button}",
        (40, height - 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "Move index finger | Pinch to click | Press Q to exit",
        (40, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    # Show final AR interface
    cv2.imshow(
        "Hand Tracking AR UI",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# CLEANUP
# ==========================================

cap.release()
hands.close()
cv2.destroyAllWindows()