import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import os

# Initialize Mediapipe
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

# Drawing parameters
colors = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255),
    (255, 165, 0), (128, 0, 128), (255, 20, 147), (0, 191, 255)
]
color_names = ["Blue", "Green", "Red", "Yellow", "Orange", "Purple", "Pink", "Sky Blue"]
colorIndex = 0
pen_thickness = 6
eraser_on = False

# Initialize the canvas
paintWindow = np.ones((471, 636, 3), dtype=np.uint8) * 255
paintWindow = cv2.rectangle(paintWindow, (40, 1), (140, 65), (0, 0, 0), 2)
paintWindow = cv2.rectangle(paintWindow, (160, 1), (255, 65), (255, 0, 0), 2)
paintWindow = cv2.rectangle(paintWindow, (275, 1), (370, 65), (0, 255, 0), 2)
paintWindow = cv2.rectangle(paintWindow, (390, 1), (485, 65), (0, 0, 255), 2)
paintWindow = cv2.rectangle(paintWindow, (505, 1), (600, 65), (0, 255, 255), 2)

cv2.putText(paintWindow, "CLEAR", (49, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
cv2.putText(paintWindow, "BLUE", (185, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
cv2.putText(paintWindow, "GREEN", (298, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
cv2.putText(paintWindow, "RED", (420, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
cv2.putText(paintWindow, "YELLOW", (520, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)

# Initialize deque points for drawing
bpoints = [deque(maxlen=1024)]
gpoints = [deque(maxlen=1024)]
rpoints = [deque(maxlen=1024)]
ypoints = [deque(maxlen=1024)]
opoints = [deque(maxlen=1024)]
ppoints = [deque(maxlen=1024)]
pkpoints = [deque(maxlen=1024)]
sbpoints = [deque(maxlen=1024)]

blue_index = 0
green_index = 0
red_index = 0
yellow_index = 0
orange_index = 0
purple_index = 0
pink_index = 0
sky_blue_index = 0

# Shape recognition variables
recognition_cooldown = 0
shape_detected = ""
shape_display_time = 0
shape_image = None

# Webcam input
cap = cv2.VideoCapture(0)

# Create windows
cv2.namedWindow("Mzamo Tshapha Hand Gesture", cv2.WINDOW_AUTOSIZE)
cv2.namedWindow("Canvas Window", cv2.WINDOW_AUTOSIZE)

# Create sample images for recognition
def create_sample_images():
    # Create a ball image
    ball_img = np.zeros((100, 100, 3), dtype=np.uint8)
    ball_img[:] = (240, 240, 240)  # Light gray background
    cv2.circle(ball_img, (50, 50), 40, (0, 165, 255), -1)  # Orange ball
    cv2.imwrite("ball.jpg", ball_img)
    
    # Create a house image
    house_img = np.zeros((100, 100, 3), dtype=np.uint8)
    house_img[:] = (240, 240, 240)  # Light gray background
    # House body
    cv2.rectangle(house_img, (25, 60), (75, 95), (0, 100, 255), -1)  # Orange house
    # Roof
    pts = np.array([[20, 60], [80, 60], [50, 35]], np.int32)
    cv2.fillPoly(house_img, [pts], (30, 70, 200))  # Blue roof
    # Door
    cv2.rectangle(house_img, (45, 70), (55, 95), (50, 50, 150), -1)  # Blue door
    cv2.imwrite("house.jpg", house_img)

# Check if sample images exist, create if not
if not os.path.exists("ball.jpg") or not os.path.exists("house.jpg"):
    create_sample_images()

# Load shape images
ball_img = cv2.imread("ball.jpg")
house_img = cv2.imread("house.jpg")

# Shape recognition function
def recognize_shapes(canvas):
    global shape_detected
    
    # Convert to grayscale and threshold
    gray = cv2.cvtColor(canvas[67:], cv2.COLOR_BGR2GRAY)  # Skip the top toolbar
    _, thresh = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        # Skip small contours
        if cv2.contourArea(contour) < 500:
            continue
            
        # Approximate the contour
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        # Check for circle (ball)
        perimeter = cv2.arcLength(contour, True)
        if perimeter > 0:
            circularity = 4 * np.pi * cv2.contourArea(contour) / (perimeter ** 2)
            if 0.7 <= circularity <= 1.3:  # Circle detection threshold
                shape_detected = "Ball"
                return True
        
        # Check for house (rectangle with triangle on top)
        if len(approx) == 5:  # House typically has 5 points (roof + body corners)
            # Get bounding rect
            x, y, w, h = cv2.boundingRect(approx)
            
            # Find the topmost point (roof peak)
            topmost = tuple(contour[contour[:, :, 1].argmin()][0])
            
            # Check if there's a point significantly above the body
            if y + h/3 > topmost[1]:
                shape_detected = "House"
                return True
    
    shape_detected = ""
    return False

ret = True
while ret:
    # Read frame
    ret, frame = cap.read()
    if not ret:
        break
        
    frame = cv2.flip(frame, 1)
    framergb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process frame
    result = hands.process(framergb)
    
    # Initialize mapping parameters
    h, w, _ = frame.shape
    canvas_h, canvas_w, _ = paintWindow.shape
    
    # Post-process results
    if result.multi_hand_landmarks:
        landmarks = []
        for handslms in result.multi_hand_landmarks:
            for lm in handslms.landmark:
                lmx = int(lm.x * w)
                lmy = int(lm.y * h)
                landmarks.append([lmx, lmy])
            mpDraw.draw_landmarks(frame, handslms, mpHands.HAND_CONNECTIONS)

        fore_finger = (landmarks[8][0], landmarks[8][1])
        center = fore_finger
        thumb = (landmarks[4][0], landmarks[4][1])
        cv2.circle(frame, center, pen_thickness, colors[colorIndex] if not eraser_on else (255, 255, 255), -1)
        
        # Map to canvas coordinates
        canvas_x = int(center[0] * canvas_w / w)
        canvas_y = int(center[1] * canvas_h / h)
        canvas_center = (canvas_x, canvas_y)
        
        if thumb[1] - center[1] < 30:
            bpoints.append(deque(maxlen=1024))
            blue_index += 1
            gpoints.append(deque(maxlen=1024))
            green_index += 1
            rpoints.append(deque(maxlen=1024))
            red_index += 1
            ypoints.append(deque(maxlen=1024))
            yellow_index += 1
            opoints.append(deque(maxlen=1024))
            orange_index += 1
            ppoints.append(deque(maxlen=1024))
            purple_index += 1
            pkpoints.append(deque(maxlen=1024))
            pink_index += 1
            sbpoints.append(deque(maxlen=1024))
            sky_blue_index += 1
            
        elif canvas_y <= 65:
            if 40 <= canvas_x <= 140:  # Clear Button
                bpoints = [deque(maxlen=1024)]
                gpoints = [deque(maxlen=1024)]
                rpoints = [deque(maxlen=1024)]
                ypoints = [deque(maxlen=1024)]
                opoints = [deque(maxlen=1024)]
                ppoints = [deque(maxlen=1024)]
                pkpoints = [deque(maxlen=1024)]
                sbpoints = [deque(maxlen=1024)]
                blue_index = green_index = red_index = yellow_index = orange_index = purple_index = pink_index = sky_blue_index = 0
                paintWindow[67:, :, :] = 255
                shape_detected = ""  # Reset shape detection
            elif 160 <= canvas_x <= 255:
                colorIndex = 0  # Blue
            elif 275 <= canvas_x <= 370:
                colorIndex = 1  # Green
            elif 390 <= canvas_x <= 485:
                colorIndex = 2  # Red
            elif 505 <= canvas_x <= 600:
                colorIndex = 3  # Yellow
        else:
            if eraser_on:
                cv2.circle(paintWindow, canvas_center, pen_thickness, (255, 255, 255), -1)
            else:
                if colorIndex == 0:
                    bpoints[blue_index].appendleft(center)  # Store camera coordinates
                elif colorIndex == 1:
                    gpoints[green_index].appendleft(center)
                elif colorIndex == 2:
                    rpoints[red_index].appendleft(center)
                elif colorIndex == 3:
                    ypoints[yellow_index].appendleft(center)
                elif colorIndex == 4:
                    opoints[orange_index].appendleft(center)
                elif colorIndex == 5:
                    ppoints[purple_index].appendleft(center)
                elif colorIndex == 6:
                    pkpoints[pink_index].appendleft(center)
                elif colorIndex == 7:
                    sbpoints[sky_blue_index].appendleft(center)
    else:
        bpoints.append(deque(maxlen=1024))
        blue_index += 1
        gpoints.append(deque(maxlen=1024))
        green_index += 1
        rpoints.append(deque(maxlen=1024))
        red_index += 1
        ypoints.append(deque(maxlen=1024))
        yellow_index += 1
        opoints.append(deque(maxlen=1024))
        orange_index += 1
        ppoints.append(deque(maxlen=1024))
        purple_index += 1
        pkpoints.append(deque(maxlen=1024))
        pink_index += 1
        sbpoints.append(deque(maxlen=1024))
        sky_blue_index += 1

        # Shape recognition when hand is lifted (cooldown to prevent constant recognition)
        recognition_cooldown += 1
        if recognition_cooldown > 30:  # About 1 second at 30fps
            recognize_shapes(paintWindow)
            recognition_cooldown = 0
            if shape_detected:
                shape_display_time = 30  # Display for 1 second

    # Draw on canvas
    canvas_points = [
        (bpoints, (0, 0, 255)),    # Blue in BGR
        (gpoints, (0, 255, 0)),    # Green
        (rpoints, (255, 0, 0)),    # Red
        (ypoints, (0, 255, 255)),  # Yellow
        (opoints, (0, 165, 255)),  # Orange
        (ppoints, (128, 0, 128)),  # Purple
        (pkpoints, (147, 20, 255)),# Pink
        (sbpoints, (255, 191, 0))  # Sky Blue
    ]

    for point_list, color in canvas_points:
        for j in range(len(point_list)):
            for k in range(1, len(point_list[j])):
                if point_list[j][k - 1] is None or point_list[j][k] is None:
                    continue
                # Convert to canvas coordinates for canvas drawing
                pt1 = (
                    int(point_list[j][k - 1][0] * canvas_w / w),
                    int(point_list[j][k - 1][1] * canvas_h / h)
                )
                pt2 = (
                    int(point_list[j][k][0] * canvas_w / w),
                    int(point_list[j][k][1] * canvas_h / h)
                )
                cv2.line(paintWindow, pt1, pt2, color, pen_thickness)

    # Draw on webcam feed (hand gesture window)
    gesture_points = [
        (bpoints, (255, 0, 0)),    # Blue in BGR
        (gpoints, (0, 255, 0)),    # Green
        (rpoints, (0, 0, 255)),    # Red
        (ypoints, (0, 255, 255)),  # Yellow
        (opoints, (0, 165, 255)),  # Orange
        (ppoints, (128, 0, 128)),  # Purple
        (pkpoints, (147, 20, 255)),# Pink
        (sbpoints, (255, 191, 0))  # Sky Blue
    ]

    for point_list, color in gesture_points:
        for j in range(len(point_list)):
            for k in range(1, len(point_list[j])):
                if point_list[j][k - 1] is None or point_list[j][k] is None:
                    continue
                cv2.line(frame, point_list[j][k - 1], point_list[j][k], color, pen_thickness)
    
    # Display status on frame
    cv2.putText(frame, f"Color: {color_names[colorIndex]}", (10, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(frame, f"Thickness: {pen_thickness}", (10, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(frame, f"Eraser: {'ON' if eraser_on else 'OFF'}", (10, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # Display shape recognition result in hand gesture window
    if shape_detected and shape_display_time > 0:
        # Display detection text
        cv2.putText(frame, f"Prediction: {shape_detected}", (w - 250, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        
        # Display the appropriate shape image
        if shape_detected == "Ball" and ball_img is not None:
            # Resize and place at top-right corner
            small_ball = cv2.resize(ball_img, (100, 100))
            frame[40:140, w-120:w-20] = small_ball
        elif shape_detected == "House" and house_img is not None:
            # Resize and place at top-right corner
            small_house = cv2.resize(house_img, (100, 100))
            frame[40:140, w-120:w-20] = small_house
        
        shape_display_time -= 1
    else:
        shape_detected = ""
    
    # Display the frame and canvas
    cv2.imshow("Mzamo Tshapha Hand Gesture", frame)
    cv2.imshow("Canvas Window", paintWindow)
    
    # Keyboard controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('e'):
        eraser_on = not eraser_on
    elif key == ord('c'):
        bpoints = [deque(maxlen=1024)]
        gpoints = [deque(maxlen=1024)]
        rpoints = [deque(maxlen=1024)]
        ypoints = [deque(maxlen=1024)]
        opoints = [deque(maxlen=1024)]
        ppoints = [deque(maxlen=1024)]
        pkpoints = [deque(maxlen=1024)]
        sbpoints = [deque(maxlen=1024)]
        blue_index = green_index = red_index = yellow_index = orange_index = purple_index = pink_index = sky_blue_index = 0
        paintWindow[67:, :, :] = 255
        shape_detected = ""  # Reset shape detection
    elif key in [ord(str(i)) for i in range(8)]:
        colorIndex = int(chr(key))
    elif key == ord('+'):
        pen_thickness = min(16, pen_thickness + 2)
    elif key == ord('-'):
        pen_thickness = max(2, pen_thickness - 2)

cap.release()
cv2.destroyAllWindows()