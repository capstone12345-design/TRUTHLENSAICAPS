import streamlit as st
from transformers import pipeline
from PIL import Image

# Page settings
st.set_page_config(
    page_title="TruthLensAI",
    page_icon="🔍",
    layout="wide"
)

# Website design
st.markdown("""
<style>
.stApp {
    background: linear-gradient(120deg, #080d20, #21143b);
    color: white;
}
h1 {
    text-align: center;
    font-size: 65px !important;
    font-weight: 900;
    color: #c5a5ff;
}
h2, h3 {
    color: #d7c5ff;
}
</style>
""", unsafe_allow_html=True)

# Website heading
st.markdown("<h1>TruthLensAI</h1>", unsafe_allow_html=True)

st.markdown(
    "<h3 style='text-align:center'>AI POWERED IMAGE DETECTION</h3>",
    unsafe_allow_html=True
)

st.write(
    "Upload an image to check whether it is AI generated or real."
)

# Load the AI model
@st.cache_resource
def load_model():
    return pipeline(
        "image-classification",
        model="Smogy/SMOGY-Ai-images-detector"
    )

# Upload image
st.subheader("📤 Upload Image")

uploaded_image = st.file_uploader(
    "Choose an image or drag and drop it here",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_image is not None:

    image = Image.open(uploaded_image).convert("RGB")

    st.image(image, caption="Uploaded Image", width=400)

    if st.button("🔍 Analyze Image"):

        with st.spinner("AI is analyzing your image..."):

            try:
                model = load_model()

                predictions = model(image)

                # Get the highest model prediction
                best_result = max(
                    predictions,
                    key=lambda x: x["score"]
                )

                label = best_result["label"].lower()
                confidence = best_result["score"] * 100

                # Display the result
                if label == "artificial":

                    st.markdown(
                        "<h1 style='color:#ff4242'>FAKE</h1>",
                        unsafe_allow_html=True
                    )

                elif label == "human":

                    st.markdown(
                        "<h1 style='color:#35e889'>REAL</h1>",
                        unsafe_allow_html=True
                    )

                else:
                    st.warning("Unknown model result.")
                    st.stop()

                st.subheader("Prediction Confidence")

                st.progress(int(confidence))
                st.write(f"Confidence: {confidence:.2f}%")

            except Exception as error:
                st.error("Unable to analyze the image.")
                st.write(str(error))

# How it works
st.divider()

st.subheader("How It Works")

col1, col2, col3 = st.columns(3)

with col1:
    st.write("*1. Upload*")
    st.write("Choose an image from your device.")

with col2:
    st.write("*2. Scan*")
    st.write("The pretrained AI model examines the image.")

with col3:
    st.write("*3. Review*")
    st.write("View the prediction and confidence.")

# Disclaimer
st.divider()

st.warning(
    "Disclaimer: TruthLensAI is a student AI project. "
    "AI predictions may be incorrect, especially for edited "
    "or compressed images. Confidence is not a guarantee."
)

st.caption("TruthLensAI | Class 12 AI Project")
