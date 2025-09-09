import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == '__main__':
    model = YOLO('runs/weights/best.pt')
    model.export(format='engine', simplify=True)