"""
Primitive Computer Vision-based analog clock detector.
Uses Hough transforms, Canny edges, and geometric analysis.
"""
import cv2
import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class TimeEstimate:
    hours: int
    minutes: int
    seconds: int
    confidence: float


def draw_text(img, text, org, color=(0, 255, 0), scale=0.6, thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def primitive_detect_time(frame: np.ndarray) -> Tuple[Optional[TimeEstimate], np.ndarray]:
    """
    Primitive analog clock detector using traditional CV techniques:
    - Detects clock circle using HoughCircles
    - Detects lines (hands) using Canny edges + HoughLinesP
    - Analyzes hand angles to determine time
    """
    debug = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (7, 7), 1.5)

    # Detect circle (clock face) - improved parameters for better detection
    # Try multiple parameter sets for different clock sizes
    circles = None
    for param2 in [30, 25, 35, 20]:
        circles = cv2.HoughCircles(
            gray_blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=gray.shape[0] // 5,  # Reduced minimum distance
            param1=100,
            param2=param2,
            minRadius=max(20, gray.shape[0] // 10),  # Smaller minimum radius
            maxRadius=gray.shape[0] // 2,
        )
        if circles is not None:
            break

    if circles is None:
        draw_text(debug, "Clock not found", (10, 30), (0, 0, 255))
        return None, debug

    circles = np.uint16(np.around(circles))
    x0, y0, r = circles[0][0]
    cv2.circle(debug, (x0, y0), r, (0, 255, 0), 2)
    cv2.circle(debug, (x0, y0), 2, (0, 0, 255), 3)

    # ROI for clock
    mask = np.zeros_like(gray)
    cv2.circle(mask, (x0, y0), r, 255, -1)
    clock_region = cv2.bitwise_and(gray_blur, gray_blur, mask=mask)

    # Enhanced edge detection with adaptive thresholds
    # Use adaptive thresholding to handle varying lighting
    adaptive_thresh = cv2.adaptiveThreshold(
        clock_region, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    edges = cv2.Canny(clock_region, 30, 100, apertureSize=3)
    
    # Combine adaptive threshold with Canny for better edge detection
    combined_edges = cv2.bitwise_or(edges, adaptive_thresh)
    
    # Detect lines (clock hands) - try multiple thresholds
    lines = None
    for threshold in [50, 40, 60, 30]:
        lines = cv2.HoughLinesP(
            combined_edges,
            1,
            np.pi / 180,
            threshold=threshold,
            minLineLength=max(10, r * 0.2),  # Reduced minimum line length
            maxLineGap=30,  # Increased gap tolerance
        )
        if lines is not None and len(lines) > 0:
            break

    if lines is None:
        draw_text(debug, "Hands not found", (10, 30), (0, 0, 255))
        return None, debug

    # Analyze lines to find hands
    line_info = []
    for l in lines:
        x1, y1, x2, y2 = l[0]
        length = np.hypot(x2 - x1, y2 - y1)
        # Calculate angle from center
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        dx = mid_x - x0
        dy = y0 - mid_y  # invert Y so up is positive
        angle = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
        line_info.append((length, angle, (x1, y1, x2, y2)))

    # Sort by length (longest = hour/minute hand, shortest = second hand typically)
    line_info.sort(reverse=True, key=lambda t: t[0])
    
    if len(line_info) == 0:
        draw_text(debug, "No valid hands", (10, 30), (0, 0, 255))
        return None, debug

    # Identify hands: typically 3 hands (hour, minute, second)
    # Longest is usually hour+minute combined, or hour hand
    # We'll use the longest 2-3 lines
    hands = line_info[:min(3, len(line_info))]
    
    # Draw detected hands
    colors = [(255, 0, 0), (0, 255, 255), (255, 255, 0)]  # Blue, Cyan, Yellow
    for idx, (length, angle, (x1, y1, x2, y2)) in enumerate(hands):
        cv2.line(debug, (x1, y1), (x2, y2), colors[idx % len(colors)], 2)

    # Calculate time from angles
    # In analog clock: 0° = 12 o'clock, 90° = 3 o'clock, etc.
    # We need to convert: angle 0° (pointing up) = 0 minutes/seconds
    
    # Method: Use longest line as hour/minute indicator, shortest as seconds
    if len(hands) >= 2:
        # Assume longest is hour/minute hand, shortest is second hand
        hour_min_angle = hands[0][1]  # longest
        sec_angle = hands[-1][1]  # shortest
    else:
        # Only one hand detected
        hour_min_angle = hands[0][1]
        sec_angle = hands[0][1]  # same angle

    # Convert angles to time
    # Clock convention: 0° = 12:00, angles increase clockwise
    # We need to adjust: our angle 0° is pointing right (3 o'clock), need to shift
    # Standard: 0° = 12 o'clock (pointing up) = -90° in our system
    
    # Adjust angle: subtract 90° so 0° = 12 o'clock
    hour_min_angle_adj = (hour_min_angle - 90 + 360) % 360
    sec_angle_adj = (sec_angle - 90 + 360) % 360
    
    # Convert to time units
    # Hour hand: 360° = 12 hours, so 30° per hour
    # Minute hand: 360° = 60 minutes, so 6° per minute
    # Second hand: 360° = 60 seconds, so 6° per second
    
    # For hour+minute hand combined, we need to separate them
    # Simplified: use the angle to estimate both
    total_minutes = (hour_min_angle_adj / 6.0) % 60
    hours = int((hour_min_angle_adj / 30.0) % 12)
    minutes = int(total_minutes)
    seconds = int((sec_angle_adj / 6.0) % 60)
    
    # More accurate: if we have separate hour and minute hands
    if len(hands) >= 2:
        # Try to distinguish hour vs minute by length
        # Typically hour hand is shorter than minute hand
        if hands[0][0] > hands[1][0] * 1.2:
            # First is significantly longer - might be minute hand
            minute_angle = hands[0][1]
            hour_angle = hands[1][1] if len(hands) > 1 else hands[0][1]
        else:
            # Similar lengths - use both
            minute_angle = hands[0][1]
            hour_angle = hands[1][1]
        
        minute_angle_adj = (minute_angle - 90 + 360) % 360
        hour_angle_adj = (hour_angle - 90 + 360) % 360
        
        hours = int((hour_angle_adj / 30.0) % 12)
        minutes = int((minute_angle_adj / 6.0) % 60)
        
        if len(hands) >= 3:
            sec_angle_adj = (hands[2][1] - 90 + 360) % 360
            seconds = int((sec_angle_adj / 6.0) % 60)

    confidence = 0.7 if len(hands) >= 2 else 0.4
    estimate = TimeEstimate(hours=hours, minutes=minutes, seconds=seconds, confidence=confidence)

    # Draw time on debug image
    time_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    draw_text(debug, f"Time: {time_str}", (10, 30), (0, 255, 0), scale=0.7)
    draw_text(debug, f"Conf: {confidence:.2f}", (10, 50), (0, 255, 0), scale=0.5)
    
    return estimate, debug

