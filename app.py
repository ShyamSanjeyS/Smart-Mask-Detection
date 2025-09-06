import streamlit as st
from PIL import Image, ImageEnhance
import numpy as np
import cv2
import os
import tempfile
import time
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
import threading
import queue

# Setting custom Page Title and Icon with changed layout and sidebar state
st.set_page_config(page_title='Face Mask Detector', page_icon='😷', layout='centered', initial_sidebar_state='expanded')

# Global variables
RGB_img = None
face_detector_net = None
mask_detector_model = None

def local_css(file_name):
    """ Method for reading styles.css and applying necessary changes to HTML"""
    try:
        with open(file_name) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning("CSS file not found. Using default styling.")

@st.cache_resource
def load_models():
    """Load face detector and mask detector models"""
    global face_detector_net, mask_detector_model
    
    try:
        # Load face detector model
        prototxtPath = os.path.sep.join(["face_detector", "deploy.prototxt"])
        weightsPath = os.path.sep.join(["face_detector", "res10_300x300_ssd_iter_140000.caffemodel"])
        face_detector_net = cv2.dnn.readNet(prototxtPath, weightsPath)
        
        # Load mask detector model
        mask_detector_model = load_model("mask_detector.h5")
        
        return face_detector_net, mask_detector_model
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None

def detect_and_predict_mask(frame, faceNet, maskNet):
    """Detect faces and predict mask/no mask"""
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
    
    faceNet.setInput(blob)
    detections = faceNet.forward()
    
    faces = []
    locs = []
    preds = []
    
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))
            
            face = frame[startY:endY, startX:endX]
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)
            
            faces.append(face)
            locs.append((startX, startY, endX, endY))
    
    if len(faces) > 0:
        faces = np.array(faces, dtype="float32")
        preds = maskNet.predict(faces, batch_size=32)
    
    return (locs, preds)

def process_frame(frame, faceNet, maskNet):
    """Process a single frame for mask detection"""
    (locs, preds) = detect_and_predict_mask(frame, faceNet, maskNet)
    
    for (box, pred) in zip(locs, preds):
        (startX, startY, endX, endY) = box
        (mask, withoutMask) = pred
        
        label = "Mask" if mask > withoutMask else "No Mask"
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
        
        label = "{}: {:.2f}%".format(label, max(mask, withoutMask) * 100)
        
        cv2.putText(frame, label, (startX, startY - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
    
    return frame

def mask_image(image_path):
    """Process single image for mask detection"""
    global RGB_img, face_detector_net, mask_detector_model
    
    if face_detector_net is None or mask_detector_model is None:
        face_detector_net, mask_detector_model = load_models()
        if face_detector_net is None or mask_detector_model is None:
            return False
    
    try:
        image = cv2.imread(image_path)
        if image is None:
            st.error("Could not read the image file.")
            return False
            
        processed_frame = process_frame(image, face_detector_net, mask_detector_model)
        RGB_img = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        return True
    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
        return False

def process_video(video_path, output_path):
    """Process video file for mask detection"""
    global face_detector_net, mask_detector_model
    
    if face_detector_net is None or mask_detector_model is None:
        face_detector_net, mask_detector_model = load_models()
        if face_detector_net is None or mask_detector_model is None:
            return False
    
    try:
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        progress_bar = st.progress(0)
        
        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            processed_frame = process_frame(frame, face_detector_net, mask_detector_model)
            out.write(processed_frame)
            
            frame_num += 1
            progress_bar.progress(frame_num / frame_count)
        
        cap.release()
        out.release()
        progress_bar.empty()
        return True
        
    except Exception as e:
        st.error(f"Error processing video: {str(e)}")
        return False

def webcam_detection():
    """Real-time webcam detection"""
    global face_detector_net, mask_detector_model
    
    if face_detector_net is None or mask_detector_model is None:
        face_detector_net, mask_detector_model = load_models()
        if face_detector_net is None or mask_detector_model is None:
            st.error("Could not load models for webcam detection.")
            return
    
    st.markdown("### Webcam Feed")
    
    # Create placeholders
    frame_placeholder = st.empty()
    stop_button = st.button("Stop Webcam")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("Could not open webcam. Please check if it's connected and not being used by another application.")
        return
    
    try:
        while not stop_button:
            ret, frame = cap.read()
            if not ret:
                st.error("Could not read frame from webcam.")
                break
            
            # Process frame
            processed_frame = process_frame(frame, face_detector_net, mask_detector_model)
            
            # Convert to RGB for display
            rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            
            # Display frame
            frame_placeholder.image(rgb_frame, channels="RGB", use_column_width=True)
            
            # Small delay to prevent overwhelming the system
            time.sleep(0.1)
            
    except Exception as e:
        st.error(f"Error during webcam detection: {str(e)}")
    finally:
        cap.release()

def mask_detection():
    """Main function for mask detection interface"""
    local_css("css/styles.css")
    st.markdown('<h1 align="center">😷 Face Mask Detection</h1>', unsafe_allow_html=True)
    
    activities = ["Image", "Video/GIF", "Webcam"]
    st.sidebar.markdown("# Mask Detection on?")
    choice = st.sidebar.selectbox("Choose among the given options:", activities)

    if choice == 'Image':
        st.markdown('<h2 align="center">Detection on Image</h2>', unsafe_allow_html=True)
        st.markdown("### Upload your image here ⬇")
        image_file = st.file_uploader("", type=['jpg', 'jpeg', 'png'])
        
        if image_file is not None:
            our_image = Image.open(image_file)
            
            # Convert RGBA to RGB if necessary (for PNG images with transparency)
            if our_image.mode == 'RGBA':
                # Create a white background
                rgb_image = Image.new('RGB', our_image.size, (255, 255, 255))
                rgb_image.paste(our_image, mask=our_image.split()[-1])  # Use alpha channel as mask
                our_image = rgb_image
            elif our_image.mode != 'RGB':
                our_image = our_image.convert('RGB')
            
            # Create images directory if it doesn't exist
            if not os.path.exists('./images'):
                os.makedirs('./images')
            
            image_path = './images/out.jpg'
            our_image.save(image_path, 'JPEG')
            
            st.image(image_file, caption='Uploaded Image', use_column_width=True)
            st.markdown('<h3 align="center">Image uploaded successfully!</h3>', unsafe_allow_html=True)
            
            if st.button('Process Image'):
                with st.spinner('Processing image...'):
                    if mask_image(image_path):
                        if RGB_img is not None:
                            st.markdown('<h3 align="center">Processed Result:</h3>', unsafe_allow_html=True)
                            st.image(RGB_img, use_column_width=True)
                        else:
                            st.error("Error processing image. Please try again.")

    elif choice == 'Video/GIF':
        st.markdown('<h2 align="center">Detection on Video/GIF</h2>', unsafe_allow_html=True)
        st.markdown("### Upload your video or GIF here ⬇")
        video_file = st.file_uploader("", type=['mp4', 'avi', 'mov', 'gif'])
        
        if video_file is not None:
            # Create temporary file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(video_file.read())
            tfile.close()
            
            st.video(video_file)
            st.markdown('<h3 align="center">Video uploaded successfully!</h3>', unsafe_allow_html=True)
            
            if st.button('Process Video'):
                with st.spinner('Processing video... This may take a while.'):
                    output_path = './images/processed_video.mp4'
                    
                    # Create images directory if it doesn't exist
                    if not os.path.exists('./images'):
                        os.makedirs('./images')
                    
                    if process_video(tfile.name, output_path):
                        st.markdown('<h3 align="center">Processed Video:</h3>', unsafe_allow_html=True)
                        st.video(output_path)
                        st.success("Video processing completed!")
                    else:
                        st.error("Error processing video. Please try again.")
            
            # Clean up temporary file
            if os.path.exists(tfile.name):
                os.unlink(tfile.name)

    elif choice == 'Webcam':
        st.markdown('<h2 align="center">Real-time Detection on Webcam</h2>', unsafe_allow_html=True)
        
        if st.button('Start Webcam Detection'):
            webcam_detection()

if __name__ == "__main__":
    # Load models on startup
    load_models()
    mask_detection()