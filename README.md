<img width="1536" height="1024" alt="ChatGPT Image Aug 25, 2026, 08_49_41 PM" src="https://github.com/user-attachments/assets/553ec140-82cd-40db-8b7d-3680d0379500" />
# VisionDrive — Webcam-Based Virtual Steering System

**VisionDrive** is a real-time, computer-vision-based virtual steering system that allows users to control racing games using natural hand movements captured through a standard webcam.

Instead of requiring a physical steering wheel, controller, or additional sensors, VisionDrive uses **MediaPipe hand tracking, OpenCV, and Python** to interpret the driver's hand position and translate those movements into keyboard controls.

The goal of the project is to explore how **computer vision and human-computer interaction** can create a more immersive and intuitive gaming experience using nothing more than a webcam.

---

## ✨ Features

* Real-time two-hand tracking
* Natural virtual steering-wheel movement
* Forward hand movement for acceleration
* Backward hand movement for braking and reverse
* Left and right steering detection
* Steering-angle calculation
* Exponential Moving Average (EMA) smoothing
* Adjustable steering sensitivity
* Steering dead-zone to reduce unwanted movements
* Automatic tracking-loss detection
* Calibration system for different users and camera positions
* Real-time FPS monitoring
* Visual debugging interface
* Automatic keyboard input using PyDirectInput
* Works without Arduino, ESP32, controllers, or additional sensors
* Designed for browser and PC racing games using WASD controls

---

## 🎮 How It Works

VisionDrive continuously captures frames from the webcam and processes them using **MediaPipe Hands**.

MediaPipe identifies key landmarks on both hands. Instead of relying heavily on fingertips, VisionDrive uses relatively stable landmarks around the palm and knuckles.

The system calculates the relative position of both hands and interprets their movement as a virtual steering wheel.

The detected movement is then converted into keyboard commands that can be recognized by a racing game.

### Steering

Hold both hands naturally in front of the webcam as though you are gripping an invisible steering wheel.

**Turn both hands to the left**

→ Vehicle steers **LEFT**

→ Sends the `A` key

**Turn both hands to the right**

→ Vehicle steers **RIGHT**

→ Sends the `D` key

The system calculates the angle between the two tracked hands and compares it with the calibrated neutral steering position.

A configurable dead zone prevents small involuntary movements from causing unwanted steering.

---

## ⚡ Acceleration

Move both hands **forward toward the webcam** while maintaining your steering-wheel position.

As your hands move closer to the camera, they appear larger in the image.

VisionDrive detects this change in apparent hand size relative to the calibrated position.

When the forward movement crosses the acceleration threshold:

**Hands Forward → ACCELERATE → `W`**

This allows acceleration without requiring an uncomfortable finger gesture.

---

## 🛑 Brake & Reverse

Move both hands **backward, away from the webcam**, while maintaining the steering-wheel position.

The hands appear smaller compared with their calibrated size.

Once the movement passes the configured braking threshold:

**Hands Backward → BRAKE / REVERSE → `S`**

The exact behavior depends on the racing game. In most WASD-based racing games, `S` initially brakes the vehicle and then activates reverse once the vehicle stops.

---

## 🕹️ Controls

| Action          | Physical Movement                                | Game Input |
| --------------- | ------------------------------------------------ | ---------- |
| Accelerate      | Move both hands forward toward camera            | `W`        |
| Brake / Reverse | Move both hands backward away from camera        | `S`        |
| Steer Left      | Turn virtual steering wheel left                 | `A`        |
| Steer Right     | Turn virtual steering wheel right                | `D`        |
| Calibrate       | Press `C` while holding neutral driving position | `C`        |
| Exit            | Press `Q`                                        | —          |

---

## 🎯 Calibration

VisionDrive includes a calibration system so that the controls can adapt to different users, webcams, sitting positions, and hand distances.

After starting the program:

1. Sit comfortably in front of the webcam.
2. Hold both hands naturally as though gripping a steering wheel.
3. Keep the imaginary wheel straight.
4. Press **`C`**.
5. The current steering angle and hand distance are stored as the neutral position.

The interface should display:

`CALIBRATED`

All future steering and acceleration calculations are performed relative to this position.

This means you do not need to position your hands at an exact predefined location every time the program starts.

---

## 🧠 Steering Stabilization

Raw webcam tracking can contain small amounts of jitter.

To make steering smoother, VisionDrive uses an **Exponential Moving Average (EMA)** filter.

Instead of immediately reacting to every tiny movement detected by the camera, the filter combines the latest measurement with previous measurements.

This provides a balance between:

* responsiveness
* stability
* reduced steering jitter
* natural movement

Steering sensitivity and smoothing can be adjusted directly from the configuration section of the Python program.

---

## 👁️ Tracking-Loss Protection

If VisionDrive temporarily loses sight of one or both hands, it does not continue sending the previous control indefinitely.

After a configurable number of missing frames, the system:

* releases `W`
* releases `A`
* releases `S`
* releases `D`
* switches steering to neutral
* switches throttle to coast
* displays **TRACKING LOST**

Once both hands are detected again, tracking can continue.

This prevents controls from becoming stuck if the user moves outside the camera frame.

---

## 🖥️ Real-Time Interface

The webcam debug interface displays useful information including:

* detected hand landmarks
* virtual steering line
* raw steering angle
* calibrated steering angle
* smoothed steering angle
* acceleration/brake ratio
* steering state
* throttle state
* currently pressed keys
* calibration status
* tracking status
* real-time FPS

This makes it easier to understand what the computer-vision system is detecting and helps when adjusting sensitivity.

---

## 🛠️ Technology Stack

**Python**
Core programming language used for the application.

**OpenCV**
Handles webcam capture, image processing, visualization, and the real-time interface.

**MediaPipe Hands**
Provides real-time machine-learning-based hand landmark detection and tracking.

**PyDirectInput**
Converts interpreted hand movements into keyboard inputs that can be recognized by compatible games.

---

## 🔄 System Pipeline

`Webcam`

↓

`OpenCV Frame Capture`

↓

`MediaPipe Hand Detection`

↓

`Hand Landmark Extraction`

↓

`Palm Position + Hand Size Calculation`

↓

`Steering Angle Calculation`

↓

`EMA Smoothing`

↓

`Gesture / Movement Classification`

↓

`W / A / S / D Input`

↓

`Racing Game`

---

## 📦 Requirements

* Windows PC
* Webcam
* Python 3.12
* OpenCV
* MediaPipe
* PyDirectInput

No external sensors or microcontrollers are required.

---

## ⚙️ Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Enter the project directory:

```bash
cd VisionDrive
```

Install the dependencies:

```bash
py -3.12 -m pip install opencv-python mediapipe==0.10.21 pydirectinput
```

Run VisionDrive:

```bash
py -3.12 hand_steering.py
```

Allow camera access if Windows requests permission.

---

## 🚗 Using VisionDrive With a Game

Start VisionDrive and calibrate your neutral steering position.

Then open a racing game that supports:

`W` — Accelerate
`A` — Left
`S` — Brake / Reverse
`D` — Right

Click inside the game window so that it has keyboard focus.

Keep VisionDrive running in the background.

Your hand movements will then be translated into the corresponding keyboard controls.

---

## ⚠️ Current Limitations

VisionDrive is an experimental computer-vision project and is not intended to replace a physical racing wheel.

Performance can vary depending on:

* webcam quality
* room lighting
* background complexity
* hand visibility
* camera frame rate
* distance from the webcam
* game input handling

Because the current implementation converts movement into digital WASD controls, steering is not truly analog.

---

## 🚀 Future Improvements

Possible future versions of VisionDrive could include:

* Analog virtual joystick output
* Progressive steering based on wheel angle
* Dynamic throttle intensity
* Automatic calibration
* Improved depth estimation
* Steering-wheel visualization
* Gesture-controlled handbrake
* Gear shifting
* Nitro/boost gestures
* Gamepad emulation
* User-configurable control profiles
* Improved low-light hand tracking
* Custom computer-vision models
* Performance statistics
* In-game telemetry integration

---

## 💡 Project Purpose

VisionDrive was created as an experiment in **computer vision, gesture-based interaction, and alternative gaming controls**.

The project demonstrates how webcam-based hand tracking can be transformed into meaningful real-time input without requiring dedicated hardware.

It also serves as a practical learning project involving:

**Computer Vision • Python • Human-Computer Interaction • Real-Time Processing • Gaming Input • Machine Learning**

---

## 📌 Disclaimer

VisionDrive is an experimental and educational project.

Compatibility may vary between games because different games and browsers handle simulated keyboard input differently.

---

### Drive without a wheel.

**Just a webcam, your hands, and computer vision.**
