# REAL-TIME-FACE-AGING-PROGRESSION-USING-GANS

Real-Time Face Aging Progression Using GANs is an AI-based project that predicts and visualizes how a person's face changes over time. The system uses Generative Adversarial Networks (GANs) to simulate realistic aging effects — such as wrinkles, skin tone changes, and facial structure variations — in real time.  
This model can be applied in security, forensics, social media filters, entertainment, and medical research.


 Key Features
- Real-Time Processing – Generates aging results instantly from a live webcam or uploaded image.  
- Age Progression and Regression – Allows visualization of both younger and older versions of a face.  
- Identity Preservation – Maintains key facial features and identity during transformation.  
- High-Resolution Output – Produces detailed and realistic aged images.  
- Interactive Interface – Simple front-end for uploading or capturing images, selecting age range, and viewing results.

-------------------------------------------------------------------------------------------------------------------------------------------

Tech Stack

| Category | Technologies |

Programming Languages - Python, JavaScript 
Deep Learning Frameworks - TensorFlow / PyTorch 
Libraries - OpenCV, NumPy, 
Front-End - HTML, CSS, JavaScript 
Dataset - UTKFace, CACD, FG-NET 
Tools - VS Code, Google Colab, Jupyter Notebook 

----------------------------------------------------

Working Principle

1. Data Preprocessing
   - Input images are resized, aligned, and normalized.  
   - Face landmarks are detected for accurate mapping.  

2. Model Training (GAN-based) 
   - A Generator learns to create aged versions of the input image.  
   - A Discriminator learns to distinguish between real and generated aged faces.  
   - Both networks improve together through adversarial learning.

3. Age Conditioning
   - Conditional inputs (age labels) are provided to guide the generator toward specific age ranges.

4. Identity Preservation  
   - Feature matching and cycle consistency ensure the output retains the person’s unique characteristics.

5. Real-Time Prediction 
   - The trained model runs on webcam input or uploaded images, generating aging results in seconds.

git clone https://github.com/yourusername/Real-Time-Face-Aging-Progression-Using-GANs.git
cd Real-Time-Face-Aging-Progression-Using-GANs
