# Image or Text Recognition

A comprehensive project combining **Tech Stack Recommender** (text-based career matching) and **Image Recognition** (AI-powered image classification) systems. Built as part of the DecodeLabs learning initiative.

---

## 🎯 Project 1: Tech Stack Recommender

### Overview

This project uses **TF-IDF (Term Frequency-Inverse Document Frequency)** vectorization and **cosine similarity** to analyze your skill set and recommend the most suitable tech career paths.

### Features

- **Skill-based matching**: Enter your technical skills and get personalized job role recommendations
- **Machine Learning powered**: Uses scikit-learn's TF-IDF vectorizer for intelligent text analysis
- **Similarity scoring**: Calculates match percentages using cosine similarity
- **Cold start protection**: Requires minimum 3 skills for accurate recommendations
- **Top-N recommendations**: Returns the top 3 best-matching career paths

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)

### Installation

```bash
pip install pandas scikit-learn
```

### Usage

Run the recommender system:

```bash
python recommender.py
```

When prompted, enter at least 3 skills separated by commas:

```
Enter at least 3 skills, separated by commas (e.g. Python, Cloud, Automation): Python, AWS, Docker
```

### Example Output

```
Based on your skills (Python, AWS, Docker), your top career matches are:

1. DevOps Engineer  —  85.3% match
2. Data Engineer  —  72.1% match
3. Cloud Architect  —  68.9% match
```

---

## 🖼️ Project 2: Image Recognition System

### Overview

An AI-powered image recognition system using **MobileNetV2** pre-trained on ImageNet dataset. Classifies images into 1000 different categories with confidence scores.

### Features

- **Pre-trained Model**: Uses MobileNetV2 trained on ImageNet (1000 categories)
- **High Accuracy**: Achieves excellent recognition accuracy on common objects
- **Easy to Use**: Simple command-line interface
- **Flexible Input**: Recognize your own images or download sample images
- **Top-N Results**: Shows top 5 predictions with confidence percentages

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)

### Installation

```bash
pip install tensorflow pillow numpy requests
```

### Usage

Run the image recognition system:

```bash
python image_recognition.py
```

Choose your option:
- **Option 1**: Analyze your own image
- **Option 2**: Download and analyze sample images

### Example Output

```
Analyzing: sample_cat.jpg

==================================================
  RECOGNITION RESULTS
==================================================
1. Egyptian Cat                — 37.50% confidence
2. Tabby                       — 36.70% confidence
3. Tiger Cat                   — 12.20% confidence
==================================================
```

### Supported Image Categories

The model can recognize 1000 ImageNet categories including:
- Animals (dogs, cats, birds, wildlife)
- Vehicles (cars, trucks, airplanes)
- Household items (furniture, electronics)
- Food and drinks
- Plants and nature
- And many more!

---

## 📝 Project 3: Text Extraction from Images (OCR)

### Overview

An **Optical Character Recognition (OCR)** system using **Tesseract OCR** that extracts and reads text from images. Perfect for digitizing documents, reading signs, extracting data from screenshots, and more.

### Features

- **Text Extraction**: Extract all readable text from images
- **Confidence Scores**: Get confidence ratings for each detected word
- **Multiple Formats**: Works with JPG, PNG, and other common image formats
- **Detailed Analysis**: Shows word count and average confidence
- **Easy Integration**: Simple API for use in other projects

### Prerequisites

- Python 3.10 or higher
- **Tesseract OCR** installed on your system

### Installation

**1. Install Python dependencies:**
```bash
pip install pytesseract pillow
```

**2. Install Tesseract OCR:**

- **Windows**: Download and install from [Tesseract at UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki)
- **Linux**: `sudo apt-get install tesseract-ocr`
- **macOS**: `brew install tesseract`

### Usage

Run the text extraction system:

```bash
python text_extraction.py
```

Choose your option:
- **Option 1**: Extract text from your own image
- **Option 2**: Download and extract from sample image

### Example Output

```
Processing: receipt.jpg

============================================================
  TEXT EXTRACTED FROM: receipt.jpg
============================================================
GROCERY STORE
Date: 2024-08-13
Total: $45.99
Thank you for your purchase!
============================================================

Detailed Analysis:
Average Confidence: 87.3%
Total Words Found: 12
```

### Use Cases

- **Document Digitization**: Convert printed documents to digital text
- **Receipt Scanning**: Extract data from receipts and invoices
- **Sign Reading**: Read text from photos of signs and billboards
- **Screenshot Text**: Extract text from screenshots
- **Form Processing**: Digitize filled forms and applications
- **License Plate Recognition**: Read vehicle license plates
- **Book Scanning**: Digitize pages from books and magazines

---

## 📁 Project Structure

```
Image or Text Recognition/
├── recommender.py          # Tech Stack Recommender engine
├── raw_skills.csv          # Job roles and required skills dataset
├── image_recognition.py    # Image Recognition system
├── text_extraction.py      # Text Extraction (OCR) system
├── sample_cat.jpg          # Sample image (downloaded)
├── sample_dog.jpg          # Sample image (downloaded)
└── README.md               # This file
```

---

## 🎓 Learning Outcomes

This project demonstrates:

**Text Analysis & NLP:**
- Feature extraction using TF-IDF
- Similarity measurement with cosine distance
- Building recommendation systems
- Data preprocessing with pandas

**Computer Vision & Deep Learning:**
- Using pre-trained neural networks (Transfer Learning)
- Image preprocessing and normalization
- Making predictions with CNNs
- Working with TensorFlow/Keras

**Optical Character Recognition (OCR):**
- Text extraction from images using Tesseract
- Image-to-text conversion
- Confidence scoring and validation
- Document digitization techniques

---

## 🛠️ Customization

### Tech Stack Recommender

**Adding More Job Roles:**

Edit `raw_skills.csv` and add new entries:
```csv
job_role,required_skills
Mobile Developer,Android iOS Swift Kotlin Flutter React Native
```

**Changing Number of Recommendations:**

Modify the `top_n` parameter in `main()`:
```python
results = get_top_recommendations(user_skills, df, top_n=5)
```

### Image Recognition

**Using Your Own Images:**

Simply run the script and choose option 1, then provide the path to your image.

**Changing Number of Predictions:**

In `image_recognition.py`, modify the `top_n` parameter:
```python
results = recognizer.recognize_image(image_path, top_n=10)
```

---

## 📝 Technical Details

### Tech Stack Recommender

- **Algorithm**: TF-IDF + Cosine Similarity
- **Libraries**: pandas, scikit-learn
- **Input**: User skills (comma-separated)
- **Output**: Top 3 matching job roles with percentages

### Image Recognition

- **Model**: MobileNetV2 (ImageNet pre-trained)
- **Input Size**: 224×224 pixels
- **Categories**: 1000 ImageNet classes
- **Libraries**: TensorFlow, Keras, Pillow, NumPy
- **Architecture**: Convolutional Neural Network (CNN)

### Text Extraction (OCR)

- **Engine**: Tesseract OCR
- **Languages**: English (default), supports 100+ languages
- **Libraries**: pytesseract, Pillow
- **Output**: Plain text with confidence scores
- **Accuracy**: Depends on image quality and text clarity

---

## 🤝 Contributing

Feel free to fork this project and add:
- More job roles and skills for the recommender
- Additional image recognition features
- UI/Web interface
- Model fine-tuning capabilities
- Batch image processing

---

## 📝 License

This project is created for educational purposes as part of DecodeLabs.

---

## 👨‍💻 Author

Built with ❤️ by the DecodeLabs Team

---

**Happy Coding and Image Recognition! 🎯🖼️**
