# !pip install torch Pillow pandas scikit-learn git+https://github.com/openai/CLIP.git

# CV model: image classification, zero-shot with CLIP.
# Results: multi-label, using a threshold on the confidence (softmax over the terms).
# Encoding: CSV/DataFrame with scores, a list of labels + 0/1 matrix, frequency, tf-idf.

import os

import clip
import pandas as pd
import torch
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer

# Load the model and the preprocessing pipeline
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)
#model, preprocess = clip.load("ViT-L/14", device=device)  #this is better but slower

# Folder with the images
image_folder = "Pictures"
image_files = sorted(f for f in os.listdir(image_folder)
                     if f.lower().endswith((".jpg", ".jpeg", ".png")))

# Define the list of terms
terms = ['accommodation', 'animals', 'beach', 'building_hist', 'building_modern', 'desert', 'entertainment', 'gastronomy', 'landscape', 'monument', 'mountains', 'museum', 'plantsflowers', 'road_traffic', 'shops_markets', 'sport', 'trees', 'water']

# Prompts: CLIP works better with a sentence than with a bare label like "building_hist"
prompts = {
    'accommodation':   'a photo of a hotel room or accommodation',
    'animals':         'a photo of animals',
    'beach':           'a photo of a beach',
    'building_hist':   'a photo of a historic building',
    'building_modern': 'a photo of a modern building',
    'desert':          'a photo of a desert',
    'entertainment':   'a photo of entertainment, a show or a party',
    'gastronomy':      'a photo of food, drinks or a restaurant',
    'landscape':       'a photo of a landscape',
    'monument':        'a photo of a monument or statue',
    'mountains':       'a photo of mountains',
    'museum':          'a photo of a museum',
    'plantsflowers':   'a photo of plants and flowers',
    'road_traffic':    'a photo of a road with traffic',
    'shops_markets':   'a photo of shops or a market',
    'sport':           'a photo of people doing sport',
    'trees':           'a photo of trees',
    'water':           'a photo of water, a lake, a river or the sea',
}

# Minimum confidence for a term to count as a label (multi-label)
threshold = 0.15

# Preprocess the text (only once, it is the same for every image)
text = clip.tokenize([prompts[t] for t in terms]).to(device)
with torch.no_grad():
    text_features = model.encode_text(text)
    text_features /= text_features.norm(dim=-1, keepdim=True)

scores = []   # one row of confidences per image
labels = []   # list of labels per image

for image_file in image_files:
    # Load and preprocess the image
    image_path = os.path.join(image_folder, image_file)
    image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)

    # Perform inference
    with torch.no_grad():
        image_features = model.encode_image(image)

        # Normalize features
        image_features /= image_features.norm(dim=-1, keepdim=True)

        # Compute similarity and turn it into confidences that sum to 1
        similarity = (image_features @ text_features.T).squeeze(0)
        confidence = (100.0 * similarity).softmax(dim=-1).cpu().numpy()

    # Find the index of the most similar text description
    best_match_idx = confidence.argmax()
    best_match = terms[best_match_idx]

    # Multi-label: every term above the threshold (fallback: the best match)
    image_labels = [terms[i] for i in confidence.argsort()[::-1] if confidence[i] >= threshold]
    if not image_labels:
        image_labels = [best_match]

    scores.append(confidence.round(4))
    labels.append(image_labels)
    print(f"{image_file}: {best_match} ({confidence[best_match_idx]:.2f}) -> {image_labels}")

# ---------------- Encode the results ----------------
os.makedirs("results", exist_ok=True)

# 1) Table with the confidence for every term
scores_df = pd.DataFrame(scores, index=image_files, columns=terms)
scores_df.index.name = "image"
scores_df.to_csv("results/scores.csv")

# 2) List of labels per image + 0/1 matrix (multi-hot)
labels_df = pd.DataFrame(0, index=image_files, columns=terms)
for image_file, image_labels in zip(image_files, labels):
    labels_df.loc[image_file, image_labels] = 1
labels_df.insert(0, "labels", [", ".join(l) for l in labels])
labels_df.insert(0, "best_match", scores_df.idxmax(axis=1))
labels_df.index.name = "image"
labels_df.to_csv("results/labels.csv")

# 3) Aggregation by frequency (in how many images each term appears)
frequency = labels_df[terms].sum().sort_values(ascending=False)
frequency_df = pd.DataFrame({
    "n_images": frequency,
    "share": (frequency / len(image_files)).round(3),
    "mean_confidence": scores_df.mean()[frequency.index].round(4),
})
frequency_df.to_csv("results/frequency.csv")

# 4) tf-idf weighting (each image = a document, its labels = the words)
documents = [" ".join(l) for l in labels]
vectorizer = TfidfVectorizer(vocabulary=terms, token_pattern=r"[^ ]+")
tfidf = vectorizer.fit_transform(documents)
tfidf_df = pd.DataFrame(tfidf.toarray().round(4), index=image_files, columns=terms)
tfidf_df.index.name = "image"
tfidf_df.to_csv("results/tfidf.csv")

print("\nFrequency of labels:")
print(frequency_df)
