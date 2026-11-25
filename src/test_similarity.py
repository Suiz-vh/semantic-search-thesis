from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

# Load model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Sample sentences
sentences = [
    "How can I learn programming?",
    "What are the best ways to start learning coding?",
    "What is the weather like today?"
]

# Generate embeddings
embeddings = model.encode(sentences)

# Calculate cosine similarity
similarity = cos_sim(embeddings, embeddings)

# Display results
print("Cosine Similarity Matrix:\n")
print(similarity)

print("\nComparison:")
print("Sentence A vs B:", similarity[0][1].item())
print("Sentence A vs C:", similarity[0][2].item())