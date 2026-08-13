"""
Text Extraction from Images using OCR (Optical Character Recognition)
Uses Tesseract OCR to extract and read text from images
"""

import pytesseract
from PIL import Image
import os


class TextExtractor:
    """Extract text from images using Tesseract OCR"""
    
    def __init__(self, tesseract_path=None):
        """
        Initialize the text extractor
        
        Args:
            tesseract_path: Optional path to Tesseract executable
                           (needed on Windows if not in PATH)
        """
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        
        print("Text Extractor initialized!\n")
    
    def extract_text(self, image_path: str):
        """
        Extract text from an image
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Extracted text as string
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        print(f"Processing: {image_path}")
        
        try:
            # Open the image
            img = Image.open(image_path)
            
            # Extract text using OCR
            text = pytesseract.image_to_string(img)
            
            return text.strip()
        
        except pytesseract.TesseractNotFoundError:
            return "ERROR: Tesseract is not installed or not found in PATH.\n\nPlease install Tesseract OCR:\n- Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki\n- Linux: sudo apt-get install tesseract-ocr\n- macOS: brew install tesseract"
        except Exception as e:
            return f"Error extracting text: {str(e)}"
    
    def extract_with_confidence(self, image_path: str):
        """
        Extract text with confidence scores for each word
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with text and confidence data
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        try:
            img = Image.open(image_path)
            
            # Get detailed OCR data
            data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
            
            # Extract words with confidence > 0
            words_with_conf = []
            for i, word in enumerate(data['text']):
                if word.strip() and int(data['conf'][i]) > 0:
                    words_with_conf.append({
                        'word': word,
                        'confidence': int(data['conf'][i])
                    })
            
            return {
                'full_text': ' '.join([w['word'] for w in words_with_conf]),
                'words': words_with_conf,
                'avg_confidence': sum([w['confidence'] for w in words_with_conf]) / len(words_with_conf) if words_with_conf else 0
            }
        
        except pytesseract.TesseractNotFoundError:
            return {'error': 'Tesseract not installed'}
        except Exception as e:
            return {'error': str(e)}
    
    def print_results(self, text: str, image_path: str):
        """Pretty print the extracted text"""
        print("\n" + "=" * 60)
        print(f"  TEXT EXTRACTED FROM: {os.path.basename(image_path)}")
        print("=" * 60)
        
        if text:
            print(text)
        else:
            print("(No text found in image)")
        
        print("=" * 60 + "\n")


def download_sample_text_image(url: str, filename: str):
    """Download a sample image with text"""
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
    """Main function to run text extraction"""
    print("=" * 60)
    print("   TEXT EXTRACTION SYSTEM (OCR) - DecodeLabs")
    print("=" * 60)
    print()
    
    # Initialize extractor
    extractor = TextExtractor()
    
    # Check if user wants to use their own image or sample
    print("Options:")
    print("1. Extract text from your own image")
    print("2. Download and extract from sample image")
    
    choice = input("\nEnter your choice (1 or 2): ").strip()
    
    if choice == "1":
        # User's own image
        image_path = input("Enter the path to your image: ").strip()
        
        try:
            text = extractor.extract_text(image_path)
            extractor.print_results(text, image_path)
            
            # Also show confidence scores
            print("\nDetailed Analysis:")
            result = extractor.extract_with_confidence(image_path)
            if 'error' not in result:
                print(f"Average Confidence: {result['avg_confidence']:.1f}%")
                print(f"Total Words Found: {len(result['words'])}")
            
        except Exception as e:
            print(f"Error: {e}")
    
    elif choice == "2":
        # Sample image with text
        print("\nDownloading sample text image...\n")
        
        # Sample image URL (a simple text image)
        url = "https://images.unsplash.com/photo-1484480974693-6ca0a78fb36b?w=400"
        filename = "sample_text.jpg"
        
        if download_sample_text_image(url, filename):
            try:
                text = extractor.extract_text(filename)
                extractor.print_results(text, filename)
                
                # Also show confidence scores
                print("\nDetailed Analysis:")
                result = extractor.extract_with_confidence(filename)
                if 'error' not in result:
                    print(f"Average Confidence: {result['avg_confidence']:.1f}%")
                    print(f"Total Words Found: {len(result['words'])}\n")
                    
                    # Show top 10 words with confidence
                    if result['words']:
                        print("Top words detected:")
                        for i, word_data in enumerate(result['words'][:10], 1):
                            print(f"  {i}. '{word_data['word']}' - {word_data['confidence']}% confidence")
                
            except Exception as e:
                print(f"Error: {e}")
    
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
