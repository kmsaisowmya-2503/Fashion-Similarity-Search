import streamlit as st
import torch
import faiss
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import os
import time
import random

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Fashion AI", layout="wide")

# ---------------- SESSION STATE ----------------
if "wishlist" not in st.session_state:
    st.session_state.wishlist = []
if "cart" not in st.session_state:
    st.session_state.cart = []
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙ Settings")
st.session_state.dark_mode = st.sidebar.toggle("🌙 Dark Mode")

st.sidebar.markdown("---")
st.sidebar.subheader("🔍 Filters")

color_filter = st.sidebar.selectbox(
    "Select Color",
    ["All", "Black", "White", "Blue", "Red", "Green", "Yellow", "Unknown"]
)

price_filter = st.sidebar.selectbox(
    "Price Range",
    ["All", "Below 1000", "1000-3000", "Above 3000"]
)

# ----------- TOP K SLIDER (NEW) -----------
st.sidebar.markdown("---")
k_value = st.sidebar.slider("Top K Recommendations", 1, 50, 20)

# --- REJECTION SENSITIVITY ---
st.sidebar.markdown("---")
distance_limit = st.sidebar.slider("Rejection Threshold", 0.5, 1.5, 0.90)
show_scores = st.sidebar.checkbox("Show Best Match Score")

# ---------------- SIDEBAR DISPLAY ----------------
def render_sidebar_list(title, items, key_prefix):
    st.sidebar.markdown("---")
    st.sidebar.subheader(title)
    for item in items:
        col1, col2 = st.sidebar.columns([3,1])
        col1.write(item)
        if col2.button("❌", key=f"{key_prefix}_{item}"):
            items.remove(item)
            st.rerun()

render_sidebar_list("❤️ Wishlist", st.session_state.wishlist, "rem_wish")
render_sidebar_list("🛒 Cart", st.session_state.cart, "rem_cart")

# ---------------- THEME STYLING ----------------
bg_color = "#111111" if st.session_state.dark_mode else "#f5f5f5"
text_color = "white" if st.session_state.dark_mode else "black"
card_color = "#1e1e1e" if st.session_state.dark_mode else "white"

st.markdown(f"""
<style>
body {{ background-color: {bg_color}; color: {text_color}; }}
.product-card {{
    background: {card_color};
    padding: 15px;
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    margin-bottom: 20px;
    text-align: center;
}}
.badge {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 10px;
    background: #007bff;
    color: white;
    font-size: 10px;
}}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL & DATA ----------------
@st.cache_resource
def load_assets():
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()
    index = faiss.read_index("fashion.index")
    image_paths = np.load("image_paths.npy", allow_pickle=True)
    return model, processor, index, image_paths

model, processor, index, image_paths = load_assets()

# ---------------- METADATA GENERATION ----------------
@st.cache_data
def get_metadata(_paths):
    meta = {}
    colors = ["black", "white", "blue", "red", "green", "yellow"]
    for path in _paths:
        base = os.path.basename(path).lower()
        found_color = "Unknown"
        for c in colors:
            if c in base: found_color = c.capitalize()
        meta[path] = {
            "name": f"Item {os.path.splitext(os.path.basename(path))[0]}",
            "price": random.randint(500, 4500),
            "color": found_color
        }
    return meta

metadata = get_metadata(image_paths)

# ---------------- INPUT VALIDATION ----------------
fashion_labels = [
    "t-shirt","shirt","top","dress","jeans","trousers","jacket",
    "kurti","hoodie","sweater","skirt","shoes","sneakers","sandals",
    "bag","handbag","fashion clothing","apparel"
]

non_fashion_labels = [
    "dog","cat","car","bike","food","tree","house","phone",
    "laptop","animal","bird","mountain","beach"
]

def is_fashion_text(query):
    query = query.lower().strip()
    return any(word in query for word in fashion_labels)

def is_fashion_image(img, model, processor, threshold=0.60):

    candidate_labels = fashion_labels + non_fashion_labels

    inputs = processor(
        text=candidate_labels,
        images=img,
        return_tensors="pt",
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1).cpu().numpy()[0]

    best_idx = int(np.argmax(probs))
    best_label = candidate_labels[best_idx]
    best_prob = float(probs[best_idx])

    valid = (best_idx < len(fashion_labels)) and (best_prob >= threshold)

    return valid, best_label, best_prob

# ---------------- SEARCH UI ----------------
st.title(" Fashion Product Recommendation System")

search_mode = st.radio(
    "🔍 Search Mode",
    ["Text Based Search", "Image Based Search"]
)

query_text = None
query_img = None

if search_mode == "Text Based Search":
    query_text = st.text_input("Enter style (e.g., 'summer t-shirt'):")

else:
    query_img = st.file_uploader(
        "Upload fashion image:",
        type=["jpg","png","jpeg"]
    )

# ---------------- SEARCH LOGIC ----------------
if (query_text) or (query_img):

    with st.spinner("Searching for matches..."):

        with torch.no_grad():

            if search_mode == "Text Based Search":

                if not is_fashion_text(query_text):
                    st.error("🚫 Invalid Input")
                    st.warning("Please enter a fashion related query")
                    st.stop()

                inputs = processor(
                    text=[query_text],
                    return_tensors="pt",
                    padding=True
                )

                outputs = model.text_model(**inputs)
                features = model.text_projection(outputs.pooler_output)

            else:

                img = Image.open(query_img).convert("RGB")
                st.image(img, caption="Query Image", width=150)

                valid_img, pred_label, pred_score = is_fashion_image(
                    img, model, processor, threshold=0.60
                )

                if show_scores:
                    st.info(f"Image Check: {pred_label} ({pred_score:.4f})")

                if not valid_img:
                    st.error("🚫 Invalid Input Image")
                    st.warning("Please upload a fashion related image only")
                    st.stop()

                inputs = processor(images=img, return_tensors="pt")
                outputs = model.vision_model(**inputs)
                features = model.visual_projection(outputs.pooler_output)

            # Normalize embeddings
            features = features / features.norm(dim=-1, keepdim=True)
            query_emb = features.cpu().numpy().astype("float32")

        # -------- FAISS SEARCH (K USED HERE) --------
        distances, indices = index.search(query_emb, k_value)

        best_match_score = distances[0][0]

        if show_scores:
            st.info(f"Best Match Distance: {best_match_score:.4f} (Threshold: {distance_limit})")

        if best_match_score > distance_limit:
            st.error("🚫 Product Not Available")
            st.warning("The items you are looking for are not present in the Fashion Dataset")
            st.stop()

    # ---------------- DISPLAY RESULTS ----------------
    st.subheader("✨ Recommended for You")

    cols = st.columns(4)
    count = 0

    for i, idx in enumerate(indices[0]):

        path = image_paths[idx]
        item = metadata[path]
        dist = distances[0][i]

        if color_filter != "All" and item["color"] != color_filter:
            continue

        if price_filter == "Below 1000" and item["price"] >= 1000:
            continue

        elif price_filter == "1000-3000" and not (1000 <= item["price"] <= 3000):
            continue

        elif price_filter == "Above 3000" and item["price"] <= 3000:
            continue

        with cols[count % 4]:

            st.markdown('<div class="product-card">', unsafe_allow_html=True)

            st.image(Image.open(path), use_container_width=True)

            st.write(f"**{item['name']}**")

            st.write(f"₹{item['price']} | {item['color']}")

            if st.button("❤️ Wishlist", key=f"w_{idx}"):
                st.session_state.wishlist.append(item['name'])
                st.rerun()

            if st.button("🛒 Add to Cart", key=f"c_{idx}"):
                st.session_state.cart.append(item['name'])
                st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)

        count += 1

    if count == 0:
        st.info("No items match your specific filters.")