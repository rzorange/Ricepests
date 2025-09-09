import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == '__main__':
    model = YOLO('runs/weights/best.pt')
    model.predict(source='000003.jpg',
                  project='runs/detect',
                  name='baseline',
                )