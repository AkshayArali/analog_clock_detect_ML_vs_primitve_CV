## Analog Clock Detection Comparison: Primitive CV vs ML

This project compares two approaches for detecting time from analog clocks using computer vision:

- **Primitive CV**: Traditional computer vision techniques (Hough transforms, Canny edges, geometric analysis)
- **ML-Based**: Deep learning approach using a PyTorch CNN

The application runs **both methods simultaneously** on each frame and displays them **side-by-side** with real-time performance and accuracy metrics.

### Features

- **Side-by-side comparison**: Both methods process the same frame simultaneously
- **Real-time metrics**: FPS, processing time, CPU usage, and accuracy
- **Accuracy tracking**: Compares detected time against actual system time
- **Visual feedback**: Shows detected clock hands, time, and confidence scores

### Installation

1. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Usage

Run the application:
```bash
python main.py
```

**Controls:**
- `q` - Quit the application
- `r` - Reset statistics

### Display Layout

The application shows:
- **Left side**: Primitive CV method with detected clock and hands
- **Right side**: ML-based method with detected clock and hands
- **Bottom panel**: Real-time metrics for both methods including:
  - Detected time
  - Time error (difference from actual time)
  - Confidence score
  - FPS (frames per second)
  - Average processing time (ms)
  - CPU usage (%)
  - Accuracy percentage

### How It Works

#### Primitive CV Method
1. Converts frame to grayscale and applies Gaussian blur
2. Uses HoughCircles to detect the clock face
3. Applies Canny edge detection within the clock region
4. Uses HoughLinesP to detect clock hands
5. Analyzes hand angles to calculate time

#### ML-Based Method
1. Preprocesses frame (resize, normalize)
2. Feeds through a CNN model (ClockDetectionModel)
3. Model outputs hour, minute, second predictions
4. Includes confidence estimation

### ML Model

The default ML model is a randomly initialized CNN for demonstration. To use a trained model:

1. Train your model on analog clock images
2. Save the model weights to `models/clock_model.pth`
3. The application will automatically load it if available

### Metrics Explained

- **FPS**: Frames processed per second (higher is better)
- **Avg Proc**: Average processing time per frame in milliseconds (lower is better)
- **CPU**: Average CPU usage percentage
- **Time Error**: Difference between detected time and actual time in seconds (lower is better)
- **Accuracy**: Percentage of detections within 5 seconds of actual time

### Project Structure

```
.
├── main.py                 # Main application with split-screen display
├── primitive_detector.py   # Primitive CV detection implementation
├── ml_detector.py          # ML-based detection implementation
├── metrics.py              # Metrics collection and accuracy calculation
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

### Requirements

- Python 3.7+
- OpenCV (cv2)
- NumPy
- PyTorch
- psutil

### Notes

- The application uses your system's default camera
- For best results, ensure good lighting and a clear view of the analog clock
- The ML model requires training on clock images for accurate predictions
- Both methods run on the same frame for fair comparison
