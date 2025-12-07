"""
ML-based analog clock detector using PyTorch CNN.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple
from primitive_detector import TimeEstimate, draw_text


class ClockDetectionModel(nn.Module):
    """
    CNN model for analog clock time detection.
    Architecture: Feature extraction + regression head for (hour, minute, second).
    """
    
    def __init__(self):
        super().__init__()
        # Feature extraction
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))  # 4x4
        )
        
        # Regression head for time prediction
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 3)  # hour, minute, second (continuous values)
        )
        
        # Confidence head
        self.confidence_head = nn.Sequential(
            nn.Linear(256 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.features(x)
        flat_features = torch.flatten(features, 1)
        time_pred = self.regressor(flat_features)
        confidence = self.confidence_head(flat_features)
        return time_pred, confidence


def load_ml_model(device: torch.device) -> ClockDetectionModel:
    """Load ML model (or create new if no checkpoint exists)."""
    model = ClockDetectionModel().to(device)
    model.eval()
    
    # Try to load trained weights if available
    try:
        checkpoint_path = "models/clock_model.pth"
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaded model from {checkpoint_path}")
    except FileNotFoundError:
        print("No trained model found. Using randomly initialized model.")
        print("Note: For accurate results, train the model on clock images.")
    
    return model


def preprocess_frame(frame: np.ndarray, target_size: int = 128) -> torch.Tensor:
    """Preprocess frame for ML model input."""
    # Resize
    resized = cv2.resize(frame, (target_size, target_size))
    # BGR to RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    # Normalize to [0, 1]
    tensor = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    return tensor


def ml_detect_time(frame: np.ndarray, model: ClockDetectionModel, device: torch.device) -> Tuple[Optional[TimeEstimate], np.ndarray]:
    """
    ML-based clock time detection.
    """
    debug = frame.copy()
    
    # Preprocess
    tensor = preprocess_frame(frame, target_size=128).to(device)
    
    with torch.no_grad():
        time_pred, confidence_pred = model(tensor)
        time_pred = time_pred[0].cpu().numpy()
        confidence = float(confidence_pred[0].cpu().item())
    
    # Convert predictions to time values
    # Model outputs continuous values, we need to map to valid ranges
    hours = int(np.clip(round(time_pred[0]), 0, 11))  # 0-11 (12-hour format)
    minutes = int(np.clip(round(time_pred[1]), 0, 59))
    seconds = int(np.clip(round(time_pred[2]), 0, 59))
    
    # Adjust confidence based on prediction validity
    if confidence < 0.3:
        confidence = 0.3  # Minimum confidence
    
    estimate = TimeEstimate(hours=hours, minutes=minutes, seconds=seconds, confidence=confidence)
    
    # Draw results on debug image
    time_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    draw_text(debug, f"Time: {time_str}", (10, 30), (255, 255, 0), scale=0.7)
    draw_text(debug, f"Conf: {confidence:.2f}", (10, 50), (255, 255, 0), scale=0.5)
    
    return estimate, debug

