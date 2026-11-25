from sentence_transformers import SentenceTransformer

# Load pretrained model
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

# Display results
print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)

print("\nFirst sentence:")
print(sentences[0])

print("\nFirst embedding:")
print(embeddings[0])

print("\nEmbedding dimension:")
print(len(embeddings[0]))