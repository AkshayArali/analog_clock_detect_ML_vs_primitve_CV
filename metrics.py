"""
Metrics collection and accuracy calculation for clock detection.
"""
import time
from dataclasses import dataclass, field
from typing import Optional
from primitive_detector import TimeEstimate


@dataclass
class ModeStats:
    """Statistics for a detection mode."""
    name: str
    frame_count: int = 0
    total_proc_time: float = 0.0
    last_fps: float = 0.0
    cpu_samples: int = 0
    cpu_total: float = 0.0
    correct_detections: int = 0
    total_time_errors: float = 0.0  # Sum of time differences in seconds
    
    def update(self, proc_time: float):
        self.frame_count += 1
        self.total_proc_time += proc_time
        if self.total_proc_time > 0:
            self.last_fps = self.frame_count / self.total_proc_time

    def record_cpu(self, cpu_percent: float):
        self.cpu_samples += 1
        self.cpu_total += cpu_percent
    
    def record_accuracy(self, detected: TimeEstimate, actual: Optional[TimeEstimate] = None):
        """Record accuracy if actual time is provided."""
        if actual is None:
            return
        
        # Calculate time difference in seconds
        detected_sec = detected.hours * 3600 + detected.minutes * 60 + detected.seconds
        actual_sec = actual.hours * 3600 + actual.minutes * 60 + actual.seconds
        
        # Handle 12-hour wrap-around
        diff = abs(detected_sec - actual_sec)
        diff = min(diff, 43200 - diff)  # 12 hours = 43200 seconds
        
        self.total_time_errors += diff
        
        # Consider correct if within 5 seconds
        if diff <= 5:
            self.correct_detections += 1

    @property
    def avg_proc_ms(self) -> float:
        if self.frame_count == 0:
            return 0.0
        return (self.total_proc_time / self.frame_count) * 1000.0

    @property
    def avg_cpu(self) -> float:
        if self.cpu_samples == 0:
            return 0.0
        return self.cpu_total / self.cpu_samples
    
    @property
    def accuracy_percent(self) -> float:
        if self.frame_count == 0:
            return 0.0
        return (self.correct_detections / self.frame_count) * 100.0
    
    @property
    def avg_time_error_sec(self) -> float:
        if self.frame_count == 0:
            return 0.0
        return self.total_time_errors / self.frame_count


def calculate_time_difference(detected: TimeEstimate, actual: TimeEstimate) -> float:
    """Calculate time difference in seconds between detected and actual time."""
    detected_sec = detected.hours * 3600 + detected.minutes * 60 + detected.seconds
    actual_sec = actual.hours * 3600 + actual.minutes * 60 + actual.seconds
    
    diff = abs(detected_sec - actual_sec)
    # Handle 12-hour wrap-around
    diff = min(diff, 43200 - diff)
    return diff


def get_actual_time() -> TimeEstimate:
    """Get current actual time from system clock."""
    import datetime
    now = datetime.datetime.now()
    return TimeEstimate(
        hours=now.hour % 12,
        minutes=now.minute,
        seconds=now.second,
        confidence=1.0
    )


def print_summary(stats_primitive: ModeStats, stats_ml: ModeStats):
    """Print comparison summary of both modes."""
    def fmt(s: ModeStats) -> str:
        return (
            f"{s.name}:\n"
            f"  Frames: {s.frame_count}\n"
            f"  Avg Processing: {s.avg_proc_ms:.2f} ms\n"
            f"  FPS: {s.last_fps:.2f}\n"
            f"  Avg CPU: {s.avg_cpu:.1f}%\n"
            f"  Accuracy: {s.accuracy_percent:.1f}%\n"
            f"  Avg Time Error: {s.avg_time_error_sec:.2f} sec"
        )

    print("\n" + "="*50)
    print("PERFORMANCE COMPARISON")
    print("="*50)
    print(fmt(stats_primitive))
    print()
    print(fmt(stats_ml))
    print("="*50)

    # Determine winners
    fps_winner = "Primitive" if stats_primitive.last_fps > stats_ml.last_fps else "ML"
    if stats_primitive.last_fps == stats_ml.last_fps:
        fps_winner = "Tie"
    
    accuracy_winner = "Primitive" if stats_primitive.accuracy_percent > stats_ml.accuracy_percent else "ML"
    if stats_primitive.accuracy_percent == stats_ml.accuracy_percent:
        accuracy_winner = "Tie"
    
    speed_winner = "Primitive" if stats_primitive.avg_proc_ms < stats_ml.avg_proc_ms else "ML"
    if stats_primitive.avg_proc_ms == stats_ml.avg_proc_ms:
        speed_winner = "Tie"
    
    print(f"\nWinner by FPS: {fps_winner}")
    print(f"Winner by Accuracy: {accuracy_winner}")
    print(f"Winner by Speed (lower is better): {speed_winner}")
    print("="*50 + "\n")

