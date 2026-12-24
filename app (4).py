from flask import Flask, request, render_template_string
from transformers import pipeline
from PIL import Image
from io import BytesIO
import base64

app = Flask(__name__)

# This is the pretrained AI model used for image detection.
model_name = "Smogy/SMOGY-Ai-images-detector"

# The model will load when the first image is scanned.
model = None


def load_model():
    global model

    if model is None:
        model = pipeline(
            "image-classification",
            model=model_name
        )

    return model


# This page displays the scan result.
result_page = """
<!DOCTYPE html>
<html>
<head>
    <title>TruthLensAI Result</title>
    <style>
        body {
            background: linear-gradient(120deg, #080d20, #21143b);
            color: white;
            font-family: Arial;
            text-align: center;
            padding: 40px 15px;
        }

        .box {
            max-width: 650px;
            margin: 30px auto;
            padding: 30px;
            background: #171c38;
            border: 1px solid #66549c;
            border-radius: 18px;
        }

        h1 {
            font-size: 65px;
            color: #b99aff;
        }

        .real {
            color: #36e68b;
            font-size: 85px;
            font-weight: bold;
        }

        .fake {
            color: #ff5268;
            font-size: 85px;
            font-weight: bold;
        }

        .confidence {
            font-size: 24px;
        }

        img {
            max-width: 90%;
            max-height: 300px;
            margin: 20px;
            border-radius: 12px;
        }

        a {
            display: inline-block;
            padding: 13px 25px;
            background: #6555e9;
            color: white;
            text-decoration: none;
            border-radius: 8px;
        }

        p { color: #c0bad4; }
    </style>
</head>

<body>
    <div class="box">
        <h1>TruthLensAI</h1>
        <h2>SCAN RESULT</h2>

        {% if error %}
            <h2>{{ error }}</h2>
        {% else %}
            <div class="{{ 'real' if result == 'REAL' else 'fake' }}">
                {{ result }}
            </div>

            <p class="confidence">
                Confidence: {{ confidence }}%
            </p>

            <img src="data:image/jpeg;base64,{{ photo }}" alt="Uploaded image">
        {% endif %}

        <br><br>
        <a href="https://YOUR-GITHUB-USERNAME.github.io/YOUR-REPOSITORY/">
            Scan Another Image
        </a>

        <p>Disclaimer: AI predictions can sometimes be incorrect.</p>
    </div>
</body>
</html>
"""


def check_image(image):
    # The AI model predicts the category of the image.
    predictions = load_model()(image)

    # Get the prediction with the highest score.
    best_result = max(predictions, key=lambda x: x["score"])

    label = best_result["label"].lower()
    score = best_result["score"]

    # Convert the model's class name into our website result.
    if any(word in label for word in ["fake", "ai", "generated", "synthetic"]):
        result = "FAKE"
    elif any(word in label for word in ["real", "authentic", "human"]):
        result = "REAL"
    else:
        raise ValueError("The model returned an unknown class label.")

    confidence = round(score * 100, 2)

    return result, confidence


@app.route("/analyze", methods=["POST"])
def analyze():

    uploaded_image = request.files.get("image")

    if uploaded_image is None or uploaded_image.filename == "":
        return "Please upload an image."

    try:
        image = Image.open(uploaded_image).convert("RGB")

        result, confidence = check_image(image)

        # Convert the image into a format that can be shown on the result page.
        image.thumbnail((600, 600))

        photo_data = BytesIO()
        image.save(photo_data, format="JPEG")
        photo = base64.b64encode(photo_data.getvalue()).decode("utf-8")

        return render_template_string(
            result_page,
            result=result,
            confidence=confidence,
            photo=photo,
            error=None
        )

    except Exception as error:
        return render_template_string(
            result_page,
            error="Could not scan this image: " + str(error),
            result=None,
            confidence=None,
            photo=None
        )


@app.route("/")
def home():
    return "TruthLensAI Python backend is working!"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
