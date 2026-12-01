# TrafficAI 🚦
## Intelligent Indian Traffic Sign Detection, Recognition and Driver Alert System

TrafficAI is an academic machine learning project that detects and classifies Indian traffic signs using computer vision and deep learning.

## Features
- Traffic sign detection using YOLO
- Traffic sign classification using MobileNetV2
- Image-based traffic sign recognition
- Interactive Streamlit interface
- Annotated detection results
- Traffic sign safety information

## Model Performance

### YOLO Detector — Validation
| Metric | Score |
|---|---:|
| Precision | 80.78% |
| Recall | 88.97% |
| mAP@50 | 91.84% |
| mAP@50-95 | 85.82% |

### MobileNetV2 Classifier — Test
| Metric | Score |
|---|---:|
| Accuracy | 74.68% |
| Weighted F1-score | 74.45% |

The detector and classifier metrics were measured separately. They are not the end-to-end accuracy of the complete application.

## Project Structure

- `app/app.py` — Streamlit application
- `src/predict.py` — prediction pipeline
- `models/fine_tuned_mobilenetv2.keras` — trained classifier
- `outputs/yolo_training/traffic_sign_detector/weights/best.pt` — trained YOLO detector
- `outputs/cleaned_class_names.json` — class-name mapping

## Installation

Install Python dependencies:

`pip install -r requirements.txt`

## Run the Application

From the project root:

`streamlit run app/app.py`

## Dataset

The dataset is not included in this repository because it is several gigabytes in size.

## Technologies
Python, YOLO, TensorFlow, MobileNetV2, OpenCV, NumPy, Streamlit

## Limitations
- Predictions may vary with lighting, image quality, angle and distance.
- Some traffic signs may be misclassified.
- This is an academic demonstration, not a certified driving-safety system.

## Future Improvements
- Improve classification accuracy
- Add more diverse traffic sign images
- Test on more real-world road images
- Add continuous live-video detection
- Optimize for real-time deployment

## Author
Ann Mary Biju  
B.Tech — Artificial Intelligence and Machine Learning
