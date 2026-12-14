# Practical: Object Detection using Faster R-CNN
# Pretrained ResNet50 + Feature Pyramid Network (FPN)

from pathlib import Path
import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2
)


# Step 1: Environment setup

print("\n========== STEP 1: ENVIRONMENT SETUP ==========")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH = Path("detector_weights.pth")

print("Using device:", device)
print("PyTorch version:", torch.__version__)


# Step 2: Load pretrained model

print("\n========== STEP 2: MODEL LOADING ==========")

# Pretrained weights from the COCO object detection dataset
weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT

if CKPT_PATH.exists():

    # Initialize architecture without downloading pretrained weights
    model = fasterrcnn_resnet50_fpn_v2(
        weights=None,
        weights_backbone=None
    ).to(device)

    # Restore previously saved model parameters
    model.load_state_dict(
        torch.load(CKPT_PATH, map_location=device, weights_only=True)
    )

    print("Model loaded from local checkpoint.")

else:

    # Download and load pretrained weights
    model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(device)

    # Save model weights for future use
    torch.save(model.state_dict(), CKPT_PATH)

    print("Pretrained model downloaded and saved.")

# Set model to inference mode
model.eval()


# Step 3: Configure image preprocessing

print("\n========== STEP 3: PREPROCESSING ==========")

# Convert PIL images into tensors with pixel values between 0 and 1
preprocess = weights.transforms()

# Retrieve COCO category names
categories = weights.meta["categories"]

print("Number of category entries:", len(categories))
print("Model: Faster R-CNN ResNet50 FPN V2")


# Step 4: Define object detection function

def detect_image(image_path, out_path="detected.png", score_thresh=0.6):

    # Load image and convert it into three-channel RGB format
    img = Image.open(image_path).convert("RGB")

    print("Input image:", image_path)
    print("Image dimensions:", img.size)
    print("Confidence threshold:", score_thresh)

    # Preprocess image and move tensor to CPU/GPU
    x = preprocess(img).to(device)

    print("Image tensor shape:", x.shape)

    # Disable gradient tracking because no training is required
    with torch.no_grad():

        # Faster R-CNN accepts a list of image tensors
        # [0] retrieves predictions for the first image
        pred = model([x])[0]

    # Create drawing object for bounding boxes and labels
    draw = ImageDraw.Draw(img)
    hits = []

    # Iterate through bounding boxes, class labels and confidence scores
    for box, label_id, score in zip(
        pred["boxes"], pred["labels"], pred["scores"]
    ):

        confidence = score.item()

        # Ignore predictions below the confidence threshold
        if confidence < score_thresh:
            continue

        # Bounding box coordinates: top-left and bottom-right
        x1, y1, x2, y2 = box.tolist()

        # Convert numerical class ID into object name
        name = categories[label_id.item()]

        # Store detected object information
        hits.append({
            "object": name,
            "confidence": round(confidence, 3),
            "box": [round(v, 1) for v in [x1, y1, x2, y2]]
        })

        # Draw bounding box around detected object
        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=3
        )

        # Draw object name and confidence above bounding box
        draw.text(
            (x1, max(0, y1 - 14)),
            f"{name} {confidence:.2%}",
            fill="red"
        )

    # Save annotated image
    img.save(out_path)

    return hits


# Step 5: Perform object detection

if __name__ == "__main__":

    print("\n========== STEP 4: OBJECT DETECTION ==========")

    detections = detect_image(
        image_path="image.png",
        out_path="detected.png",
        score_thresh=0.6
    )

    # Step 6: Display detection results

    print("\n========== STEP 5: DETECTION RESULTS ==========")

    print("Total objects detected:", len(detections))

    print(f"\n{'Object':<20}{'Confidence':<15}{'Bounding Box'}")
    print("-" * 65)

    for detection in detections:
        print(
            f"{detection['object']:<20}"
            f"{detection['confidence']:<15.2%}"
            f"{detection['box']}"
        )

    print("\nOutput image saved as: detected.png")
    print("Object detection completed successfully.")