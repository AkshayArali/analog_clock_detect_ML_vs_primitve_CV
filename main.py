"""
Main application for comparing Primitive CV vs ML-based analog clock detection.
Displays both methods side-by-side with real-time metrics.
"""
import time
import cv2
import numpy as np
import psutil
import torch
from typing import Optional

from primitive_detector import primitive_detect_time, TimeEstimate, draw_text
from ml_detector import ml_detect_time, load_ml_model, ClockDetectionModel
from metrics import ModeStats, get_actual_time, print_summary, calculate_time_difference


def create_split_screen(primitive_frame: np.ndarray, ml_frame: np.ndarray, 
                       stats_primitive: ModeStats, stats_ml: ModeStats,
                       estimate_primitive: Optional[TimeEstimate],
                       estimate_ml: Optional[TimeEstimate],
                       actual_time: TimeEstimate) -> np.ndarray:
    """Create side-by-side split screen display."""
    h, w = primitive_frame.shape[:2]
    
    # Create combined frame (side by side)
    combined = np.zeros((h, w * 2, 3), dtype=np.uint8)
    
    # Place primitive on left, ML on right
    combined[:, :w] = primitive_frame
    combined[:, w:] = ml_frame
    
    # Draw divider line
    cv2.line(combined, (w, 0), (w, h), (255, 255, 255), 2)
    
    # Add labels
    draw_text(combined, "PRIMITIVE CV", (10, h - 20), (0, 255, 0), scale=0.8, thickness=2)
    draw_text(combined, "ML-BASED", (w + 10, h - 20), (255, 255, 0), scale=0.8, thickness=2)
    
    # Add metrics panel at the bottom (increased height to prevent overlap)
    panel_height = 240
    panel = np.zeros((panel_height, w * 2, 3), dtype=np.uint8)
    
    # Actual time at the very top center (separate from metrics)
    actual_str = f"ACTUAL TIME: {actual_time.hours:02d}:{actual_time.minutes:02d}:{actual_time.seconds:02d}"
    text_size = cv2.getTextSize(actual_str, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
    text_x = (w * 2 - text_size[0]) // 2
    draw_text(panel, actual_str, (text_x, 25), (255, 255, 0), scale=0.9, thickness=2)
    
    # Draw separator line below actual time
    cv2.line(panel, (0, 40), (w * 2, 40), (128, 128, 128), 1)
    
    # Primitive metrics (left side) - starting below separator
    y_offset = 55
    draw_text(panel, "PRIMITIVE METRICS", (10, y_offset), (0, 255, 0), scale=0.7, thickness=2)
    y_offset += 25
    
    if estimate_primitive:
        time_str = f"{estimate_primitive.hours:02d}:{estimate_primitive.minutes:02d}:{estimate_primitive.seconds:02d}"
        draw_text(panel, f"Detected: {time_str}", (10, y_offset), (255, 255, 255), scale=0.6)
        y_offset += 20
        
        # Calculate accuracy
        time_diff = calculate_time_difference(estimate_primitive, actual_time)
        draw_text(panel, f"Time Error: {time_diff:.1f} sec", (10, y_offset), 
                 (0, 255, 0) if time_diff <= 5 else (0, 165, 255) if time_diff <= 30 else (0, 0, 255), 
                 scale=0.6)
        y_offset += 20
        draw_text(panel, f"Confidence: {estimate_primitive.confidence:.2f}", (10, y_offset), (255, 255, 255), scale=0.6)
    else:
        draw_text(panel, "No detection", (10, y_offset), (0, 0, 255), scale=0.6)
    
    y_offset += 30
    draw_text(panel, f"FPS: {stats_primitive.last_fps:.1f}", (10, y_offset), (0, 255, 255), scale=0.6)
    y_offset += 20
    draw_text(panel, f"Avg Proc: {stats_primitive.avg_proc_ms:.1f} ms", (10, y_offset), (0, 255, 255), scale=0.6)
    y_offset += 20
    draw_text(panel, f"CPU: {stats_primitive.avg_cpu:.1f}%", (10, y_offset), (0, 255, 255), scale=0.6)
    y_offset += 20
    draw_text(panel, f"Accuracy: {stats_primitive.accuracy_percent:.1f}%", (10, y_offset), (0, 255, 255), scale=0.6)
    
    # ML metrics (right side) - starting below separator
    y_offset = 55
    x_offset = w + 10
    draw_text(panel, "ML METRICS", (x_offset, y_offset), (255, 255, 0), scale=0.7, thickness=2)
    y_offset += 25
    
    if estimate_ml:
        time_str = f"{estimate_ml.hours:02d}:{estimate_ml.minutes:02d}:{estimate_ml.seconds:02d}"
        draw_text(panel, f"Detected: {time_str}", (x_offset, y_offset), (255, 255, 255), scale=0.6)
        y_offset += 20
        
        # Calculate accuracy
        time_diff = calculate_time_difference(estimate_ml, actual_time)
        draw_text(panel, f"Time Error: {time_diff:.1f} sec", (x_offset, y_offset),
                 (0, 255, 0) if time_diff <= 5 else (0, 165, 255) if time_diff <= 30 else (0, 0, 255),
                 scale=0.6)
        y_offset += 20
        draw_text(panel, f"Confidence: {estimate_ml.confidence:.2f}", (x_offset, y_offset), (255, 255, 255), scale=0.6)
    else:
        draw_text(panel, "No detection", (x_offset, y_offset), (0, 0, 255), scale=0.6)
    
    y_offset += 30
    draw_text(panel, f"FPS: {stats_ml.last_fps:.1f}", (x_offset, y_offset), (0, 255, 255), scale=0.6)
    y_offset += 20
    draw_text(panel, f"Avg Proc: {stats_ml.avg_proc_ms:.1f} ms", (x_offset, y_offset), (0, 255, 255), scale=0.6)
    y_offset += 20
    draw_text(panel, f"CPU: {stats_ml.avg_cpu:.1f}%", (x_offset, y_offset), (0, 255, 255), scale=0.6)
    y_offset += 20
    draw_text(panel, f"Accuracy: {stats_ml.accuracy_percent:.1f}%", (x_offset, y_offset), (0, 255, 255), scale=0.6)
    
    # Combine frames
    final = np.vstack([combined, panel])
    return final


def main():
    """Main application loop."""
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
    
    # Set camera resolution for better quality
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Initialize ML model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    ml_model = load_ml_model(device)
    
    # Initialize statistics
    stats_primitive = ModeStats("Primitive")
    stats_ml = ModeStats("ML")
    
    last_cpu_sample_time = time.time()
    
    print("\n" + "="*60)
    print("Analog Clock Detection Comparison")
    print("="*60)
    print("Controls:")
    print("  'q' = Quit")
    print("  'r' = Reset statistics")
    print("\nBoth methods run simultaneously on each frame.")
    print("\nNote on Performance:")
    print("  - Primitive CV uses expensive Hough transforms (slower but no model)")
    print("  - ML method uses a small CNN (faster when model is small/random)")
    print("  - For trained models, ML may be slower but more accurate")
    print("="*60 + "\n")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame.")
                break
            
            # Get actual time for accuracy comparison
            actual_time = get_actual_time()
            
            # Run primitive detection
            start_primitive = time.time()
            estimate_primitive, debug_primitive = primitive_detect_time(frame.copy())
            end_primitive = time.time()
            proc_time_primitive = end_primitive - start_primitive
            stats_primitive.update(proc_time_primitive)
            if estimate_primitive:
                stats_primitive.record_accuracy(estimate_primitive, actual_time)
            
            # Run ML detection
            start_ml = time.time()
            estimate_ml, debug_ml = ml_detect_time(frame.copy(), ml_model, device)
            end_ml = time.time()
            proc_time_ml = end_ml - start_ml
            stats_ml.update(proc_time_ml)
            if estimate_ml:
                stats_ml.record_accuracy(estimate_ml, actual_time)
            
            # Sample CPU usage
            now = time.time()
            if now - last_cpu_sample_time > 0.2:
                cpu = psutil.cpu_percent(interval=None)
                stats_primitive.record_cpu(cpu)
                stats_ml.record_cpu(cpu)
                last_cpu_sample_time = now
            
            # Create split-screen display
            display = create_split_screen(
                debug_primitive, debug_ml,
                stats_primitive, stats_ml,
                estimate_primitive, estimate_ml,
                actual_time
            )
            
            # Show window
            cv2.imshow("Analog Clock Comparison - Primitive vs ML", display)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                # Reset statistics
                stats_primitive = ModeStats("Primitive")
                stats_ml = ModeStats("ML")
                print("Statistics reset.")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print_summary(stats_primitive, stats_ml)


if __name__ == "__main__":
    main()
