# app.py
import os
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify, url_for
import base64
from PIL import Image
import io
import uuid

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULTS_FOLDER'] = 'static/results'

# Create required directories if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

# Load the face detection model (using OpenCV's pre-trained model)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Improved aging effects
def apply_aging_effects(img, age_range):
    """Apply more realistic aging effects based on age range"""
    height, width = img.shape[:2]
    
    # Create a copy of the original image to work with
    aged_img = img.copy()
    
    if "20-30" in age_range:
        # Young adult - minimal changes
        return img
        
    elif "30-45" in age_range:
        # Middle-aged
        # Apply subtle facial changes
        
        # 1. Slight forehead lines
        y_forehead = int(height * 0.2)
        forehead_region = aged_img[y_forehead:y_forehead+20, :]
        forehead_region = cv2.GaussianBlur(forehead_region, (3, 3), 0)
        aged_img[y_forehead:y_forehead+20, :] = forehead_region
        
        # 2. Subtle nasolabial folds (smile lines)
        # Add slightly darker regions around the mouth
        center_x = width // 2
        mouth_y = int(height * 0.75)
        cv2.ellipse(aged_img, (center_x, mouth_y), (width//6, height//12), 
                   0, 180, 360, (0, 0, 0), 1, cv2.LINE_AA)
        
        # 3. Slight skin texture change (less smoothing filter)
        aged_img = cv2.addWeighted(aged_img, 0.9, cv2.GaussianBlur(aged_img, (5, 5), 0), 0.1, 0)
        
        return aged_img
        
    elif "45-60" in age_range:
        # Older adult - more pronounced changes
        
        # 1. More pronounced forehead wrinkles
        y_forehead = int(height * 0.2)
        for i in range(3):
            y_line = y_forehead + i * 7
            cv2.line(aged_img, (int(width*0.3), y_line), (int(width*0.7), y_line), 
                   (50, 50, 50), 1, cv2.LINE_AA)
        
        # 2. Crow's feet (eye wrinkles)
        eye_y = int(height * 0.35)
        left_eye_x = int(width * 0.35)
        right_eye_x = int(width * 0.65)
        
        # Left eye crow's feet
        for i in range(3):
            cv2.line(aged_img, (left_eye_x + 15, eye_y + i*2), 
                   (left_eye_x + 25, eye_y + 5 + i*3), (60, 60, 60), 1, cv2.LINE_AA)
        
        # Right eye crow's feet
        for i in range(3):
            cv2.line(aged_img, (right_eye_x - 15, eye_y + i*2), 
                   (right_eye_x - 25, eye_y + 5 + i*3), (60, 60, 60), 1, cv2.LINE_AA)
        
        # 3. Deeper nasolabial folds
        center_x = width // 2
        mouth_y = int(height * 0.75)
        cv2.ellipse(aged_img, (center_x, mouth_y), (width//5, height//10), 
                   0, 180, 360, (50, 50, 50), 2, cv2.LINE_AA)
        
        # 4. Slightly grayer hair 
        # Convert to HSV to manipulate saturation
        hsv = cv2.cvtColor(aged_img, cv2.COLOR_BGR2HSV)
        # Reduce saturation in the top region (hair)
        hair_region = hsv[:int(height*0.3), :, :]
        hair_region[:, :, 1] = hair_region[:, :, 1] * 0.7  # Reduce saturation
        hsv[:int(height*0.3), :, :] = hair_region
        
        aged_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        # 5. Overall skin texture change
        aged_img = cv2.addWeighted(aged_img, 0.8, cv2.GaussianBlur(aged_img, (7, 7), 0), 0.2, 0)
        
        return aged_img
        
    elif "60+" in age_range:
        # Elderly - significant changes
        
        # 1. Pronounced wrinkles across forehead
        y_forehead = int(height * 0.2)
        for i in range(4):
            y_line = y_forehead + i * 6
            # Wavy line for more natural wrinkles
            for x in range(int(width*0.25), int(width*0.75), 10):
                x_offset = np.sin((x - width*0.25) / 30) * 2
                cv2.line(aged_img, (x, int(y_line + x_offset)), (x + 10, int(y_line + x_offset)), 
                       (40, 40, 40), 1, cv2.LINE_AA)
        
        # 2. Deep crow's feet
        eye_y = int(height * 0.35)
        left_eye_x = int(width * 0.35)
        right_eye_x = int(width * 0.65)
        
        # Left eye crow's feet
        for i in range(4):
            cv2.line(aged_img, (left_eye_x + 15, eye_y + i*2), 
                   (left_eye_x + 30, eye_y + 5 + i*4), (40, 40, 40), 1, cv2.LINE_AA)
        
        # Right eye crow's feet
        for i in range(4):
            cv2.line(aged_img, (right_eye_x - 15, eye_y + i*2), 
                   (right_eye_x - 30, eye_y + 5 + i*4), (40, 40, 40), 1, cv2.LINE_AA)
        
        # 3. Under-eye bags
        cv2.ellipse(aged_img, (left_eye_x, eye_y + 10), (15, 5), 
                   0, 0, 180, (100, 100, 100), 1, cv2.LINE_AA)
        cv2.ellipse(aged_img, (right_eye_x, eye_y + 10), (15, 5), 
                   0, 0, 180, (100, 100, 100), 1, cv2.LINE_AA)
        
        # 4. Deep nasolabial folds and marionette lines
        center_x = width // 2
        mouth_y = int(height * 0.75)
        
        # Nasolabial folds
        cv2.ellipse(aged_img, (center_x, mouth_y), (width//4, height//8), 
                   0, 180, 360, (40, 40, 40), 2, cv2.LINE_AA)
        
        # Marionette lines (from corners of mouth down)
        mouth_width = width // 4
        left_mouth = center_x - mouth_width//2
        right_mouth = center_x + mouth_width//2
        
        cv2.line(aged_img, (left_mouth, mouth_y), (left_mouth - 5, mouth_y + 20), 
               (40, 40, 40), 1, cv2.LINE_AA)
        cv2.line(aged_img, (right_mouth, mouth_y), (right_mouth + 5, mouth_y + 20), 
               (40, 40, 40), 1, cv2.LINE_AA)
        
        # 5. Age spots
        num_spots = np.random.randint(5, 15)
        for _ in range(num_spots):
            x = np.random.randint(width // 4, 3 * width // 4)
            y = np.random.randint(height // 4, 3 * height // 4)
            spot_size = np.random.randint(2, 5)
            color = (np.random.randint(50, 90), np.random.randint(70, 110), np.random.randint(90, 130))
            cv2.circle(aged_img, (x, y), spot_size, color, -1)
            cv2.GaussianBlur(aged_img[max(0, y-10):min(height, y+10), max(0, x-10):min(width, x+10)], 
                           (5, 5), 0, aged_img[max(0, y-10):min(height, y+10), max(0, x-10):min(width, x+10)])
        
        # 6. Significantly gray hair
        hsv = cv2.cvtColor(aged_img, cv2.COLOR_BGR2HSV)
        
        # Reduce saturation in the top region (hair)
        hair_region = hsv[:int(height*0.3), :, :]
        hair_region[:, :, 1] = hair_region[:, :, 1] * 0.4  # Reduce saturation a lot
        
        # Increase value slightly for grayer appearance
        hair_region[:, :, 2] = np.clip(hair_region[:, :, 2] * 1.2, 0, 255)
        
        hsv[:int(height*0.3), :, :] = hair_region
        aged_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        # 7. Overall skin texture change
        aged_img = cv2.addWeighted(aged_img, 0.7, cv2.GaussianBlur(aged_img, (9, 9), 0), 0.3, 0)
        
        return aged_img
    
    # Default case
    return img

def preprocess_image(image_data):
    """Convert base64 image to OpenCV format"""
    if ',' in image_data:
        image_data = image_data.split(',')[1]
    image = Image.open(io.BytesIO(base64.b64decode(image_data)))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

def detect_face(image):
    """Detect and extract face from the image with better padding"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
    
    if len(faces) == 0:
        # If no face detected, use the whole image
        height, width = image.shape[:2]
        return cv2.resize(image, (256, 256)), True
    
    # Use the largest face detected
    largest_face_idx = 0
    largest_face_area = 0
    
    for i, (x, y, w, h) in enumerate(faces):
        if w * h > largest_face_area:
            largest_face_area = w * h
            largest_face_idx = i
    
    x, y, w, h = faces[largest_face_idx]
    
    # Add padding around the face (25% each side)
    padding_x = int(w * 0.25)
    padding_y = int(h * 0.25)
    
    # Extract face with padding, being careful not to go out of bounds
    height, width = image.shape[:2]
    
    x1 = max(0, x - padding_x)
    y1 = max(0, y - padding_y)
    x2 = min(width, x + w + padding_x)
    y2 = min(height, y + h + padding_y)
    
    face_img = image[y1:y2, x1:x2]
    
    # Resize to a standard size (256x256 for better quality)
    return cv2.resize(face_img, (256, 256)), False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_image():
    try:
        # Get the base64 image data
        data = request.json
        image_data = data['image']
        age_range = data['age_range']
        
        # Preprocess the image
        image = preprocess_image(image_data)
        
        # Detect face
        face_img, used_whole_image = detect_face(image)
        if face_img is None:
            return jsonify({'error': 'No face detected in the image'})
        
        # Apply aging effects
        aged_face = apply_aging_effects(face_img, age_range)
        
        if used_whole_image:
            # If we used the whole image because no face was detected, log a warning
            print("Warning: No face was detected, using the entire image")
        
        # Save the result
        result_id = str(uuid.uuid4())
        result_path = os.path.join(app.config['RESULTS_FOLDER'], f'{result_id}.jpg')
        cv2.imwrite(result_path, aged_face)
        
        # Convert the aged face to base64 for direct display
        _, buffer = cv2.imencode('.jpg', aged_face)
        aged_face_b64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'aged_face': f'data:image/jpeg;base64,{aged_face_b64}',
            'result_path': url_for('static', filename=f'results/{result_id}.jpg')
        })
    
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return jsonify({'error': str(e)})

@app.route('/static/img/create_placeholder', methods=['POST'])
def create_placeholder():
    os.makedirs('static/img', exist_ok=True)
    # Create a simple placeholder image if it doesn't exist
    placeholder_path = os.path.join('static/img', 'placeholder.png')
    if not os.path.exists(placeholder_path):
        # Create a blank 300x300 image with text
        img = np.ones((300, 300, 3), dtype=np.uint8) * 240  # Light gray background
        cv2.putText(img, "No Image", (75, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
        cv2.imwrite(placeholder_path, img)
    return jsonify({"success": True})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
