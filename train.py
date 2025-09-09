import warnings, os
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('data.yaml')
    model.train(data='/root/Ricepests/data.yaml',
                epochs=200,
                batch=32,
                project='runs/train',
                name='data',
                )