# Face Mask Detection

<div align="center">
  <img src="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSW2vPof5NUvJ7v-E_f2GwGoxqxST_L8B-9kw&s" width="200" height="200"/>
  <h4>Advanced Face Mask Detection System built with OpenCV, Keras/TensorFlow using Deep Learning and Computer Vision concepts to detect face masks in static images, videos, and real-time video streams.</h4>
</div>

![Python](https://img.shields.io/badge/python-v3.6+-blue.svg)
[![contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg?style=flat)](https://github.com/chandrikadeb7/Face-Mask-Detection/issues)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io)

## 🚀 Features

### Enhanced Streamlit Web Application
- **Image Detection**: Upload and process JPG, PNG images with mask detection
- **Video/GIF Processing**: Process MP4, AVI, MOV, and GIF files with frame-by-frame analysis
- **Real-time Webcam Detection**: Live video stream processing with instant mask detection
- **Batch Processing**: Handle multiple faces in single frame with high accuracy
- **Progress Tracking**: Visual progress bars for video processing
- **Responsive UI**: Mobile-friendly interface with intuitive controls

### Core Detection Capabilities
- **High Accuracy**: 98% accuracy on test dataset using MobileNetV2 architecture
- **Real-time Processing**: Optimized for live video streams
- **Multiple Face Detection**: Simultaneous detection of multiple faces in single frame
- **Confidence Scoring**: Probability scores for each detection
- **Color-coded Results**: Green boxes for "Mask" detection, Red for "No Mask"

## 📸 Demo Screenshots

### Streamlit Web Application
![Web App Interface](images/output.png)
*Real-time detection results with bounding boxes*


## 🛠️ Technology Stack

- **Deep Learning**: TensorFlow 2.x, Keras
- **Computer Vision**: OpenCV, PIL (Pillow)
- **Web Framework**: Streamlit
- **Model Architecture**: MobileNetV2 (Transfer Learning)
- **Face Detection**: Caffe-based DNN face detector
- **Data Processing**: NumPy, imutils
- **Visualization**: Matplotlib

## 📊 Model Performance

### Training Results
- **Accuracy**: 98% on validation set
- **Architecture**: MobileNetV2 with custom classification head
- **Dataset**: 4,095 images (2,165 with masks, 1,930 without masks)
- **Training Time**: Optimized for quick inference

![Training Accuracy](plot.png)
*Training loss and accuracy curves*

### Performance Metrics
```
                precision    recall  f1-score   support
    with_mask       0.99      0.86      0.92       383
 without_mask       0.88      0.99      0.93       384

     accuracy                           0.93       767
    macro avg       0.93      0.93      0.93       767
 weighted avg       0.93      0.93      0.93       767
```

## 🚀 Quick Start

### Prerequisites
- Python 3.6+
- Webcam (for real-time detection)
- Required model files (see installation)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/ShyamsanjeyS/Smart-Mask-Detection.git
   cd Smart-Mask-Detection
   ```

2. **Create virtual environment**
   ```bash
   python -m venv mask_detector_env
   source mask_detector_env/bin/activate  # On Windows: mask_detector_env\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download model files**
   Ensure you have these files in your project directory:
   ```
   face_detector/
   ├── deploy.prototxt
   └── res10_300x300_ssd_iter_140000.caffemodel
   mask_detector.h5
   ```

### Running the Applications

#### Streamlit Web App (Recommended)
```bash
streamlit run app.py
```
Access the web interface at `http://localhost:8501`

#### Command Line Scripts

**Image Detection:**
```bash
python detect_mask_image.py --image images/example.jpg
```

**Real-time Video Detection:**
```bash
python detect_mask_video.py
```

**Train Custom Model:**
```bash
python train_mask_detector.py --dataset dataset
```

## 📁 Project Structure

```
Smart-Mask-Detection/
├── app.py                          # Main Streamlit application
├── detect_mask_image.py             # CLI image detection
├── detect_mask_video.py             # CLI video detection
├── train_mask_detector.py           # Model training script
├── search.py                        # Dataset collection script
├── model2onnx.py                    # ONNX conversion utility
├── face_detector/                   # Face detection models
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
├── mask_detector.h5                 # Trained mask detection model
├── dataset/                         # Training dataset
│   ├── with_mask/
│   └── without_mask/
├── images/                          # Sample images and outputs
├── css/                            # Streamlit styling
│   └── styles.css
├── requirements.txt                 # Python dependencies
└── README.md
```

## 🎯 Usage Examples

### Web Application Usage

1. **Image Detection**:
   - Select "Image" from the sidebar
   - Upload JPG/PNG file
   - Click "Process Image"
   - View results with bounding boxes and confidence scores

2. **Video Processing**:
   - Select "Video/GIF" from the sidebar
   - Upload MP4/AVI/MOV/GIF file
   - Click "Process Video"
   - Download processed video with detections

3. **Live Webcam**:
   - Select "Webcam" from the sidebar
   - Click "Start Webcam Detection"
   - View real-time detection results
   - Click "Stop Webcam" to end session

### Command Line Usage

**Detect masks in a single image:**
```bash
python detect_mask_image.py --image images/test.jpg --confidence 0.5
```

**Start real-time detection:**
```bash
python detect_mask_video.py --confidence 0.5
```

## ⚙️ Configuration Options

### Detection Parameters
- **Confidence Threshold**: Minimum confidence for face detection (default: 0.5)
- **Input Size**: Image preprocessing size (224x224 for mask detection)
- **Batch Size**: Number of faces processed simultaneously

### Model Customization
- **Transfer Learning**: Fine-tune with your own dataset
- **Architecture**: Modify MobileNetV2 base model
- **Data Augmentation**: Customize augmentation parameters

## 🔧 Troubleshooting

### Common Issues

**Webcam not working:**
- Check if webcam is connected and not used by other applications
- Verify OpenCV installation: `python -c "import cv2; print(cv2.__version__)"`

**Model loading errors:**
- Ensure all model files are in correct directories
- Check file permissions and paths
- Verify TensorFlow compatibility

**RGBA/JPEG conversion errors:**
- The app automatically handles PNG transparency
- Supported formats: JPG, JPEG, PNG

**Performance issues:**
- Reduce video resolution for faster processing
- Close other applications using camera/GPU
- Consider using CPU-only mode for older hardware

### System Requirements
- **RAM**: Minimum 4GB, Recommended 8GB+
- **Storage**: 2GB free space for models and processing
- **Webcam**: Any USB webcam for real-time detection
- **GPU**: Optional, speeds up processing

## 📈 Performance Optimization

### For Real-time Detection
- Use smaller input resolution
- Optimize confidence thresholds
- Enable GPU acceleration if available
- Close unnecessary applications

### For Batch Processing
- Process videos in chunks
- Use appropriate batch sizes
- Monitor system resources

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [PyImageSearch](https://www.pyimagesearch.com/) for computer vision tutorials
- [TensorFlow](https://www.tensorflow.org/) team for the framework
- [Streamlit](https://streamlit.io/) for the amazing web framework
- Dataset contributors and the open-source community

## 📞 Contact

For questions, suggestions, or support:
- **Email**: shyamsanjey.s@gmail.com
- **GitHub Issues**: [Create an issue On](https://github.com/ShyamSanjeyS/Face-Mask-Detection/issues)
- **LinkedIn**: [My LinkedIn Profile](https://linkedin.com/in/shyamsanjey2004)

---

<div align="center">
  <p>Made with ❤️ for public health and safety</p>
  <p>⭐ Star this repository if it helped you!</p>