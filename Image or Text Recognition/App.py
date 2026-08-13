import cv2
import numpy as np
import streamlit as st
from PIL import Image

from ocr_core import preprocess, extract_text, draw_confidence_boxes, PSM_MODES


st.set_page_config(page_title="OCR Studio", layout="wide")

st.title("OCR Studio")
st.caption("Upload an image for OCR extraction, or a text file to view its contents directly.")

with st.sidebar:
    st.header("Settings")

    psm_label = st.selectbox("Page segmentation mode", list(PSM_MODES.keys()))
    psm_value = PSM_MODES[psm_label]

    confidence_threshold = st.slider(
        "Confidence threshold (%)", min_value=0, max_value=100, value=80
    )

    show_preprocessed = st.checkbox("Show preprocessed image", value=True)
    show_boxes = st.checkbox("Show confidence boxes on original", value=True)

IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "bmp", "tiff"]
TEXT_EXTENSIONS = ["txt"]

uploaded_file = st.file_uploader(
    "Upload an image or a .txt file",
    type=IMAGE_EXTENSIONS + TEXT_EXTENSIONS,
)

if uploaded_file is not None:
    file_extension = uploaded_file.name.rsplit(".", 1)[-1].lower()

    if file_extension in TEXT_EXTENSIONS:
        # Plain text file: already digital text, no OCR needed.
        raw_bytes = uploaded_file.read()
        try:
            text_content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text_content = raw_bytes.decode("latin-1")

        st.subheader("Text File Contents")
        st.text_area("Result", text_content, height=300)

        word_count = len(text_content.split())
        char_count = len(text_content)
        m1, m2 = st.columns(2)
        m1.metric("Word count", word_count)
        m2.metric("Character count", char_count)

        st.download_button(
            "Download text (.txt)",
            data=text_content,
            file_name=f"copy_{uploaded_file.name}",
            mime="text/plain",
        )

    elif file_extension in IMAGE_EXTENSIONS:
        # Image file: run it through the OCR pipeline.
        pil_image = Image.open(uploaded_file).convert("RGB")
        image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        with st.spinner("Processing..."):
            processed = preprocess(image)
            result = extract_text(
                processed, psm=psm_value, confidence_threshold=confidence_threshold
            )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original")
            st.image(pil_image, use_container_width=True)

        with col2:
            if show_preprocessed:
                st.subheader("Preprocessed")
                st.image(processed, use_container_width=True)

        if show_boxes:
            st.subheader("Confidence Map")
            st.caption("Green = accepted (>= threshold), Red = rejected")
            boxed = draw_confidence_boxes(image, result["words"])
            boxed_rgb = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB)
            st.image(boxed_rgb, use_container_width=True)

        st.subheader("Extracted Text")
        st.text_area("Result", result["full_text"], height=150)

        m1, m2, m3 = st.columns(3)
        m1.metric("Average confidence", f"{result['avg_confidence']:.1f}%")
        m2.metric("Words detected", result["total_words_detected"])
        m3.metric("Words accepted", result["words_accepted"])

        with st.expander("Word-level breakdown"):
            for word in result["words"]:
                status = "accepted" if word["accepted"] else "rejected"
                st.write(f"**{word['text']}** — {word['confidence']:.1f}% ({status})")

        col_a, col_b = st.columns(2)
        with col_a:
            st.download_button(
                "Download text (.txt)",
                data=result["full_text"],
                file_name="extracted_text.txt",
                mime="text/plain",
            )
        with col_b:
            import json
            st.download_button(
                "Download details (.json)",
                data=json.dumps(result, indent=2),
                file_name="ocr_result.json",
                mime="application/json",
            )
else:
    st.info("Upload an image (PNG, JPG, JPEG, BMP, TIFF) or a .txt file to get started.")