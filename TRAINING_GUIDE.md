# Step-by-Step Guide: Training and Loading ML Model Weights

This guide will walk you through training a model for analog clock detection and loading it into the application.

## Prerequisites

- Python 3.7+
- PyTorch installed
- A dataset of analog clock images with time labels

## Step 1: Prepare Your Dataset

### Option A: Create Your Own Dataset

1. **Collect Images:**
   - Take photos/videos of analog clocks at different times
   - Ensure good lighting and clear clock faces
   - Vary angles, distances, and clock designs

2. **Label Your Data:**
   Create a CSV file (`clock_dataset.csv`) with columns:
   ```
   image_path,hour,minute,second
   images/clock_001.jpg,3,15,30
   images/clock_002.jpg,9,45,0
   ...
   ```

### Option B: Use Synthetic Data

Generate synthetic clock images programmatically (recommended for quick testing).

## Step 2: Create Training Script

Create a file `train_model.py`:

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import os
from ml_detector import ClockDetectionModel

class ClockDataset(Dataset):
    def __init__(self, csv_file, image_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.data.iloc[idx]['image_path'])
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (128, 128))
        
        hour = self.data.iloc[idx]['hour']
        minute = self.data.iloc[idx]['minute']
        second = self.data.iloc[idx]['second']
        
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        
        # Target: [hour, minute, second] as continuous values
        target = torch.tensor([hour, minute, second], dtype=torch.float32)
        
        return image, target

def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataset and dataloader
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomRotation(10),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ])
    
    dataset = ClockDataset('clock_dataset.csv', 'images/')
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)
    
    # Initialize model
    model = ClockDetectionModel().to(device)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # Training loop
    num_epochs = 50
    model.train()
    
    for epoch in range(num_epochs):
        running_loss = 0.0
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            time_pred, confidence = model(images)
            loss = criterion(time_pred, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        scheduler.step()
        avg_loss = running_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/clock_model.pth')
    print("Model saved to models/clock_model.pth")

if __name__ == "__main__":
    train_model()
```

## Step 3: Run Training

```bash
python train_model.py
```

This will:
- Load your dataset
- Train the model for 50 epochs
- Save weights to `models/clock_model.pth`

## Step 4: Verify Model Loading

The application automatically loads the model if it exists. When you run `main.py`, you should see:

```
Loaded model from models/clock_model.pth
```

If you see:
```
No trained model found. Using randomly initialized model.
```

Then the model file wasn't found. Check:
- File exists at `models/clock_model.pth`
- File path is correct
- File permissions allow reading

## Step 5: Test Your Trained Model

Run the application:
```bash
python main.py
```

The ML-based method should now show more accurate time predictions!

## Quick Start: Generate Synthetic Data

If you want to quickly test the training pipeline, here's a script to generate synthetic clock images:

```python
# generate_synthetic_data.py
import cv2
import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

def draw_clock(hour, minute, second, size=128):
    """Draw an analog clock with given time."""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    center = (size // 2, size // 2)
    radius = size // 2 - 10
    
    # Draw clock face
    cv2.circle(img, center, radius, (0, 0, 0), 2)
    
    # Draw numbers
    for i in range(12):
        angle = np.radians(i * 30 - 90)
        x = int(center[0] + (radius - 15) * np.cos(angle))
        y = int(center[1] + (radius - 15) * np.sin(angle))
        cv2.putText(img, str(i if i > 0 else 12), (x-5, y+5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    # Calculate hand angles
    hour_angle = np.radians((hour % 12) * 30 + minute * 0.5 - 90)
    minute_angle = np.radians(minute * 6 - 90)
    second_angle = np.radians(second * 6 - 90)
    
    # Draw hour hand
    hour_length = radius * 0.5
    hour_x = int(center[0] + hour_length * np.cos(hour_angle))
    hour_y = int(center[1] + hour_length * np.sin(hour_angle))
    cv2.line(img, center, (hour_x, hour_y), (0, 0, 0), 3)
    
    # Draw minute hand
    minute_length = radius * 0.7
    minute_x = int(center[0] + minute_length * np.cos(minute_angle))
    minute_y = int(center[1] + minute_length * np.sin(minute_angle))
    cv2.line(img, center, (minute_x, minute_y), (0, 0, 0), 2)
    
    # Draw second hand
    second_length = radius * 0.8
    second_x = int(center[0] + second_length * np.cos(second_angle))
    second_y = int(center[1] + second_length * np.sin(second_angle))
    cv2.line(img, center, (second_x, second_y), (255, 0, 0), 1)
    
    return img

# Generate dataset
os.makedirs('images', exist_ok=True)
data = []

for i in range(1000):  # Generate 1000 images
    hour = np.random.randint(0, 12)
    minute = np.random.randint(0, 60)
    second = np.random.randint(0, 60)
    
    img = draw_clock(hour, minute, second)
    filename = f'images/clock_{i:04d}.jpg'
    cv2.imwrite(filename, img)
    
    data.append({
        'image_path': filename,
        'hour': hour,
        'minute': minute,
        'second': second
    })

# Save CSV
df = pd.DataFrame(data)
df.to_csv('clock_dataset.csv', index=False)
print(f"Generated {len(data)} synthetic clock images")
```

Run it:
```bash
python generate_synthetic_data.py
python train_model.py
```

## Troubleshooting

**Model not loading:**
- Check file path: `models/clock_model.pth`
- Verify file exists: `ls models/clock_model.pth`
- Check file permissions

**Poor accuracy:**
- Increase training epochs
- Add more diverse training data
- Adjust learning rate
- Add data augmentation

**Training errors:**
- Ensure dataset CSV format is correct
- Check image paths in CSV match actual files
- Verify image sizes are consistent

## Notes

- The model architecture in `ml_detector.py` must match the saved weights
- Training on GPU is much faster than CPU
- More training data = better accuracy
- Consider using transfer learning from pre-trained models for better results

