# Hand Gesture Drawing App

![Hand_Drawing_Example](https://github.com/user-attachments/assets/0e94fd45-2769-4dfd-965c-acbef40fce4c)


This project is a Hand Gesture Drawing App using OpenCV, Mediapipe, and Numpy. It allows you to draw on the screen using hand gestures detected via your webcam.

## Features

- Draw with different colors (Blue, Green, Red, Yellow, Orange, Sky Blue)
- Adjust drawing pen thickness (2px, 5px, 10px)
- Draw shapes such as circles and house
- Clear the canvas
- Toggle between drawing and erasing modes

## Alright B here are the steps for Installation

1. pip install opencv-python mediapipe    

2. Install the dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3. Follow VScode error handling to fix problems     

## Usage

1. Ensure your webcam is connected and functioning properly.
2. Run the following command to start the application:
    ```bash
    python app2.py 

3. A new window will open showing the webcam feed with the drawing canvas overlay.
4. Use your hand gestures to draw on the canvas:
   - **Hand Gestures**: Move your index finger to draw lines. Close your index finger and thumb to stop drawing.
   - **Colors**: Select different colors by touching the corresponding color boxes on the left side of the screen.
   - **Shapes**: Draw circle on screen and a ball figure will appear .
   - **Clear Canvas**: Clear the canvas by touching the "CLEAR" button at the top left of the screen.

5. Press `q` to quit the application.
