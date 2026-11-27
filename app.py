import streamlit as st
import cv2
import numpy as np

from image_processing import (
    convert_to_grayscale,
    apply_gaussian_filter,
    apply_median_filter,
    apply_histogram_equalization,
    apply_thresholding,
    analyze_image,
    create_histogram
)


# PAGE CONFIGURATION
st.set_page_config(
    page_title="Grayscale Image Processing System",
    page_icon="🖼️",
    layout="wide"
)


# CUSTOM DESIGN

st.markdown("""
<style>

/* ---------- MAIN APPLICATION ---------- */

.stApp {
    background: #09090B;
    color: #F5F5F7;
    font-family: "Inter", sans-serif;
}

/* ---------- MAIN CONTENT SPACING ---------- */

.block-container {
    max-width: 1200px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

/* ---------- TYPOGRAPHY ---------- */

h1 {
    color: #F5F5F7 !important;
    font-size: 32px !important;
    font-weight: 650 !important;
    letter-spacing: -1.1px !important;
}

h2 {
    color: #F5F5F7 !important;
    font-size: 23px !important;
    font-weight: 600 !important;
    letter-spacing: -0.5px !important;
}

h3 {
    color: #F5F5F7 !important;
    font-size: 18px !important;
    font-weight: 600 !important;
}

p, label, .stMarkdown {
    color: #D1D1D6;
}

/* ---------- SIDEBAR ---------- */

section[data-testid="stSidebar"] {
    background: #111113;
    border-right: 1px solid #29292D;
}

section[data-testid="stSidebar"] * {
    color: #E5E5EA;
}

/* ---------- CARDS AND CONTAINERS ---------- */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #171719;
    border: 1px solid #303034;
    border-radius: 18px;
    padding: 12px;
    transition: all 0.25s ease;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #48484F;
}

/* ---------- BUTTONS ---------- */

.stButton > button {
    background: #0A84FF;
    color: #FFFFFF;
    border: 1px solid #0A84FF;
    border-radius: 12px;
    padding: 10px 22px;
    font-size: 14px;
    font-weight: 600;
    transition: all 0.25s ease;
}

.stButton > button:hover {
    background: #3295FF;
    border-color: #3295FF;
    color: #FFFFFF;
    transform: translateY(-2px);
    box-shadow: 0 5px 18px rgba(10,132,255,0.20);
}

.stButton > button:active {
    transform: scale(0.98);
}

/* ---------- FILE UPLOADER ---------- */

div[data-testid="stFileUploader"] {
    background: #171719;
    border: 1px dashed #48484D;
    border-radius: 16px;
    padding: 14px;
    transition: all 0.25s ease;
}

div[data-testid="stFileUploader"]:hover {
    border-color: #0A84FF;
    background: #1B1B20;
}

/* ---------- IMAGE DISPLAY ---------- */

.stImage img {
    border-radius: 14px;
    border: 1px solid #303034;
    transition: transform 0.3s ease;
}

.stImage img:hover {
    transform: scale(1.01);
}

/* ---------- INPUT FIELDS ---------- */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background: #202023;
    color: #F5F5F7;
    border-radius: 10px;
    border-color: #38383D;
}

/* ---------- SLIDERS ---------- */

.stSlider [data-baseweb="slider"] {
    color: #0A84FF;
}

/* ---------- DIVIDERS ---------- */

hr {
    border-color: #303034;
    opacity: 0.7;
}

/* ---------- CHECKBOXES ---------- */

.stCheckbox label {
    color: #D1D1D6;
}

/* ---------- EXPANDERS ---------- */

div[data-testid="stExpander"] {
    background: #171719;
    border: 1px solid #303034;
    border-radius: 14px;
}

/* ---------- STATUS MESSAGES ---------- */

div[data-testid="stAlert"] {
    background: #171719;
    border-radius: 12px;
    border: 1px solid #303034;
}

/* ---------- SCROLLBAR ---------- */

::-webkit-scrollbar {
    width: 7px;
}

::-webkit-scrollbar-track {
    background: #09090B;
}

::-webkit-scrollbar-thumb {
    background: #424248;
    border-radius: 10px;
}

/* ---------- SMOOTH ANIMATIONS ---------- */

button,
img,
input,
div[data-testid="stVerticalBlockBorderWrapper"] {
    transition: all 0.25s ease;
}

/* ---------- RESPONSIVE DESIGN ---------- */

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1.5rem;
    }

    h1 {
        font-size: 26px !important;
    }

    h2 {
        font-size: 20px !important;
    }
}

</style>
""", unsafe_allow_html=True)


# PROJECT TITLE
st.title("Intelligent Grayscale Image Processing")
st.subheader("Image Enhancement and Analysis System")

st.write(
    "Upload an image and apply different grayscale "
    "image processing techniques."
)

st.divider()


# IMAGE UPLOAD
uploaded_file = st.file_uploader(
    "Upload an Image (JPG or PNG)",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    # READ IMAGE
    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    original_image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if original_image is None:
        st.error("Unable to read this image.")
        st.stop()

    # GRAYSCALE CONVERSION
    gray_image = convert_to_grayscale(original_image)

    st.success("Image uploaded successfully!")

    height, width = gray_image.shape

    st.write(
        f"Image Dimensions: {width} × {height} pixels"
    )

    st.divider()

    # DISPLAY ORIGINAL AND GRAYSCALE IMAGES
    st.header("1. Original and Grayscale Image")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            cv2.cvtColor(
                original_image,
                cv2.COLOR_BGR2RGB
            ),
            caption="Original Image",
            use_container_width=True
        )

    with col2:
        st.image(
            gray_image,
            caption="Grayscale Image",
            use_container_width=True
        )

    st.divider()

    # IMAGE PROCESSING
    st.header("2. Image Processing Operations")

    operation = st.selectbox(
        "Select Processing Technique",
        [
            "Gaussian Filtering",
            "Median Filtering",
            "Histogram Equalization",
            "Binary Thresholding"
        ]
    )

    processed_image = gray_image.copy()

    if operation == "Gaussian Filtering":

        kernel = st.select_slider(
            "Kernel Size",
            options=[3, 5, 7, 9],
            value=5
        )

        processed_image = apply_gaussian_filter(
            gray_image, kernel
        )

    elif operation == "Median Filtering":

        kernel = st.select_slider(
            "Kernel Size",
            options=[3, 5, 7, 9],
            value=5
        )

        processed_image = apply_median_filter(
            gray_image, kernel
        )

    elif operation == "Histogram Equalization":

        processed_image = apply_histogram_equalization(
            gray_image
        )

    elif operation == "Binary Thresholding":

        threshold = st.slider(
            "Threshold Value",
            0, 255, 127
        )

        processed_image = apply_thresholding(
            gray_image, threshold
        )

    st.divider()

    # BEFORE AND AFTER COMPARISON
    st.header("3. Processed Image Comparison")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            gray_image,
            caption="Before Processing",
            use_container_width=True
        )

    with col2:
        st.image(
            processed_image,
            caption="After Processing",
            use_container_width=True
        )

    # DOWNLOAD IMAGE
    success, encoded_image = cv2.imencode(
        ".png", processed_image
    )

    if success:
        st.download_button(
            label="⬇️ Download Enhanced Image",
            data=encoded_image.tobytes(),
            file_name="processed_image.png",
            mime="image/png"
        )

    st.divider()

    # IMAGE STATISTICS
    st.header("4. Image Intensity Analysis")

    statistics = analyze_image(gray_image)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Minimum Intensity",
        statistics["Minimum Intensity"]
    )

    col2.metric(
        "Maximum Intensity",
        statistics["Maximum Intensity"]
    )

    col3.metric(
        "Mean Intensity",
        statistics["Mean Intensity"]
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Standard Deviation",
        statistics["Standard Deviation"]
    )

    col2.metric(
        "Total Pixels",
        f'{statistics["Total Pixels"]:,}'
    )

    st.divider()

    # HISTOGRAM
    st.header("5. Histogram Visualization")

    histogram_fig = create_histogram(gray_image)

    st.pyplot(histogram_fig)

    st.success(
        "Image processing completed successfully!"
    )

else:

    st.info("Please upload an image to get started.")

    st.write(
        "Supported formats: JPG, JPEG and PNG"
    )


st.divider()

st.caption(
    "An Intelligent Grayscale Image Processing "
    "and Enhancement System | Python, OpenCV and NumPy"
)