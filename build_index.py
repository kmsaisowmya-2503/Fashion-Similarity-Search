import os
import torch
import faiss
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# Load CLIP
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.eval()

dataset_path = "fashion_dataset/images"

image_paths = []
embeddings = []

print("Extracting features...")

for file in os.listdir(dataset_path):
    img_path = os.path.join(dataset_path, file)

    try:
        image = Image.open(img_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")

        with torch.no_grad():
            vision_outputs = model.vision_model(**inputs)
            pooled_output = vision_outputs.pooler_output
            image_features = model.visual_projection(pooled_output)

        image_features = torch.nn.functional.normalize(image_features, p=2, dim=-1)

        embeddings.append(image_features.cpu().numpy())
        image_paths.append(img_path)

    except Exception as e:
        print("❌ Error processing:", file)
        print("Reason:", e)

if len(embeddings) == 0:
    print("❌ No images processed!")
    exit()

embeddings = np.vstack(embeddings)

dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

faiss.write_index(index, "fashion.index")
np.save("image_paths.npy", image_paths)

print("✅ Index created successfully!")
print("Total images indexed:", len(image_paths))