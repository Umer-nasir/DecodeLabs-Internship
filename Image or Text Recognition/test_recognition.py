"""Quick test of image recognition"""

from image_recognition import ImageRecognizer
import os

# Initialize recognizer
recognizer = ImageRecognizer()

# Test with downloaded images
test_images = ["sample_cat.jpg", "sample_dog.jpg"]

for img_file in test_images:
    if os.path.exists(img_file):
        print(f"\n{'='*60}")
        print(f"Testing: {img_file}")
        print('='*60)
        results = recognizer.recognize_image(img_file, top_n=5)
        recognizer.print_results(results)
    else:
        print(f"Image not found: {img_file}")
