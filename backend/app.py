import os
import torch
from flask import Flask, jsonify
from flask_cors import CORS
from gan import Generator
import base64
from io import BytesIO
import numpy as np
from PIL import Image

# Serve the frontend directory automatically
frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend")
app = Flask(__name__, static_folder=frontend_path, static_url_path="")

# Enable CORS so the frontend can hit the API
CORS(app)

latent_dim = 100
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize model
generator = Generator(latent_dim=latent_dim)
model_path = os.path.join(os.path.dirname(__file__), "..", "models", "generator.pth")

# Attempt to load trained weights, otherwise it generates pure noise
if os.path.exists(model_path):
    generator.load_state_dict(torch.load(model_path, map_location=device))
    generator.eval()
    generator.to(device)
    print("Model loaded successfully.")
else:
    print("WARNING: Model not found. Will generate random noise. Please run train.py first.")

@app.route('/', methods=['GET'])
def serve_index():
    # Serve index.html from the frontend folder when users visit the root URL
    return app.send_static_file('index.html')

@app.route('/generate', methods=['GET'])
def generate_image():
    # Generate random latent vector
    z = torch.randn((1, latent_dim), device=device)
    
    with torch.no_grad():
        gen_img = generator(z)
        
    # Process image from tensor space to pixel space
    img_tensor = gen_img[0].cpu().detach()
    # Denormalize (-1, 1) -> (0, 1)
    img_tensor = (img_tensor + 1) / 2.0
    img_array = img_tensor.numpy() * 255.0
    img_array = np.clip(img_array, 0, 255).astype(np.uint8)
    
    # Needs to be formatted for Pillow (remove channel dim since it's grayscale)
    img_array = img_array.squeeze()
    
    img = Image.fromarray(img_array, mode='L')
    # Upscale for better visibility on frontend with smooth interpolation
    img = img.resize((256, 256), Image.BICUBIC) 
    
    # Save to base64
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    return jsonify({"image": img_str})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
