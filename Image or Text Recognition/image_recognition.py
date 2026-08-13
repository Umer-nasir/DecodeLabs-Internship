"""
Image Recognition System using Pre-trained MobileNetV2
Uses TensorFlow/Keras to classify images from 1000 ImageNet categories
"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from pathlib import Path


class ImageRecognizer:
    """Image recognition using MobileNetV2 pre-trained on ImageNet"""
    
    def __init__(self):
        """Initialize the model"""
        print("Loading MobileNetV2 model (this may take a moment on first run)...")
        self.model = MobileNetV2(weights='imagenet')
        print("[OK] Model loaded successfully!\n")
    
    def recognize_image(self, image_path: str, top_n: int = 3):
        """
        Recognize objects in an image
        
        Args:
            image_path: Path to the image file
            top_n: Number of top predictions to return
            
        Returns:
            List of tuples (label, confidence_percentage)
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        print(f"Analyzing: {image_path}")
        
        # Load and preprocess the image
        img = image.load_img(image_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)
        
        # Decode predictions
        decoded = decode_predictions(predictions, top=top_n)[0]
        
        # Format results
        results = []
        for i, (imagenet_id, label, score) in enumerate(decoded):
            label_formatted = label.replace('_', ' ').title()
            confidence = score * 100
            results.append((label_formatted, confidence))
        
        return results
    
    def print_results(self, results):
        """Pretty print the recognition results"""
        print("\n" + "=" * 50)
        print("  RECOGNITION RESULTS")
        print("=" * 50)
        
        for i, (label, confidence) in enumerate(results, start=1):
            print(f"{i}. {label:<30} — {confidence:>5.2f}% confidence")
        print("=" * 50 + "\n")


def download_sample_image(url: str, filename: str):
    """Download a sample image from URL"""
    import requests
    
    try:
        print(f"Downloading sample image: {filename}...")
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
        with open(filename, 'wb') as f:
            f.write(response.content)
        print(f"[OK] Downloaded: {filename}\n")
        return True
    except Exception as e:
        print(f"[X] Could not download image: {e}\n")
        return False


def main():
    """Main function to run image recognition"""
    print("=" * 50)
    print("   IMAGE RECOGNITION SYSTEM - DecodeLabs")
    print("=" * 50)
    print()
    
    # Initialize recognizer
    recognizer = ImageRecognizer()
    
    # Check if user wants to use their own image or sample
    print("Options:")
    print("1. Recognize your own image")
    print("2. Download and recognize sample images")
    
    choice = input("\nEnter your choice (1 or 2): ").strip()
    
    if choice == "1":
        # User's own image
        image_path = input("Enter the path to your image: ").strip()
        
        try:
            results = recognizer.recognize_image(image_path, top_n=5)
            recognizer.print_results(results)
        except Exception as e:
            print(f"Error: {e}")
    
    elif choice == "2":
        # Sample images
        print("\nDownloading sample images...\n")
        
        samples = [
            ("https://images.unsplash.com/photo-1574158622682-e40e69881006?w=400", "sample_cat.jpg"),
            ("https://images.unsplash.com/photo-1543466835-00a7907e9de1?w=400", "sample_dog.jpg"),
        ]
        
        for url, filename in samples:
            if download_sample_image(url, filename):
                try:
                    results = recognizer.recognize_image(filename, top_n=5)
                    recognizer.print_results(results)
                except Exception as e:
                    print(f"Error recognizing {filename}: {e}\n")
    
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
