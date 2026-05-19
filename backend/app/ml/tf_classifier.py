"""
TensorFlow-based ticket category classifier.

Architecture:
  Input text → TextVectorization → Embedding → GlobalAveragePooling → Dense → Softmax

The model is trained on labelled support message examples.
In production, retrain periodically as new tickets accumulate.
"""

import os
import numpy as np
import logging
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from app.models.ticket import TicketCategory
from app.config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

CATEGORIES = [c.value for c in TicketCategory]
CATEGORY_INDEX = {cat: i for i, cat in enumerate(CATEGORIES)}
INDEX_CATEGORY = {i: cat for i, cat in enumerate(CATEGORIES)}

# ── Training data ────────────────────────────────────────────────────────────
# Real-world production models have thousands of examples.
# This seed set covers the full label space for bootstrapping.
TRAINING_DATA = [
    # BILLING
    ("My payment failed and I was charged twice", "BILLING"),
    ("I need a refund for my last order", "BILLING"),
    ("My invoice shows the wrong amount", "BILLING"),
    ("How do I update my credit card information", "BILLING"),
    ("I was charged after cancelling my subscription", "BILLING"),
    ("My payment method was declined", "BILLING"),
    ("I need a copy of my receipt", "BILLING"),
    ("Why was I billed twice this month", "BILLING"),

    # TECHNICAL
    ("The app keeps crashing when I open it", "TECHNICAL"),
    ("I cannot log into my account", "TECHNICAL"),
    ("The website is showing a 500 error", "TECHNICAL"),
    ("My data is not syncing across devices", "TECHNICAL"),
    ("The API returns a 401 unauthorized error", "TECHNICAL"),
    ("The feature is not working as expected", "TECHNICAL"),
    ("I am getting a blank white screen", "TECHNICAL"),
    ("My export function is broken", "TECHNICAL"),

    # ACCOUNT
    ("I forgot my password and cannot reset it", "ACCOUNT"),
    ("I want to delete my account", "ACCOUNT"),
    ("How do I change my email address", "ACCOUNT"),
    ("My account was suspended without warning", "ACCOUNT"),
    ("I need to update my profile information", "ACCOUNT"),
    ("How do I enable two factor authentication", "ACCOUNT"),
    ("I cannot access my account settings", "ACCOUNT"),
    ("How do I change my username", "ACCOUNT"),

    # SHIPPING
    ("My order has not arrived yet", "SHIPPING"),
    ("Where is my package", "SHIPPING"),
    ("The tracking number is not working", "SHIPPING"),
    ("I need to change my delivery address", "SHIPPING"),
    ("My order shows delivered but I did not receive it", "SHIPPING"),
    ("Can I change my shipping method", "SHIPPING"),
    ("My order was returned to sender", "SHIPPING"),
    ("When will my order arrive", "SHIPPING"),

    # RETURNS
    ("I want to return a product I bought", "RETURNS"),
    ("How do I exchange an item for a different size", "RETURNS"),
    ("I received the wrong item and want to return it", "RETURNS"),
    ("The return policy says 30 days but I am past that", "RETURNS"),
    ("I need a prepaid return label", "RETURNS"),
    ("When will I receive my refund for a return", "RETURNS"),
    ("My returned item was refused at the warehouse", "RETURNS"),
    ("How do I initiate a return", "RETURNS"),

    # GENERAL
    ("What are your business hours", "GENERAL"),
    ("How do I contact customer support", "GENERAL"),
    ("Can you recommend the best plan for me", "GENERAL"),
    ("What features are included in the premium plan", "GENERAL"),
    ("How do I upgrade my subscription", "GENERAL"),
    ("Do you offer a free trial", "GENERAL"),
    ("I have a general question about your service", "GENERAL"),
    ("Can you explain how your pricing works", "GENERAL"),
]


class TicketClassifier:
    """
    TensorFlow text classification model for support ticket categorisation.

    Pipeline:
      1. TextVectorization — tokenizes and encodes raw text
      2. Embedding — 64-dim dense representation per token
      3. GlobalAveragePooling1D — sentence-level representation
      4. Dense(64, relu) — feature extraction
      5. Dense(6, softmax) — probability distribution over 6 categories
    """

    def __init__(self):
        self.model: tf.keras.Model = None
        self.vectorizer: layers.TextVectorization = None
        self._is_trained = False

    def _build_model(self, vocab_size: int = 1000, max_len: int = 100):
        """Build and compile the Keras model."""
        self.vectorizer = layers.TextVectorization(
            max_tokens=vocab_size,
            output_mode="int",
            output_sequence_length=max_len,
        )

        inputs = keras.Input(shape=(1,), dtype=tf.string)
        x = self.vectorizer(inputs)
        x = layers.Embedding(vocab_size + 1, 64, mask_zero=True)(x)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(len(CATEGORIES), activation="softmax")(x)

        self.model = keras.Model(inputs, outputs)
        self.model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    def train(self):
        """Train the classifier on the seed training data."""
        logger.info("Training TensorFlow ticket classifier...")

        texts = [t for t, _ in TRAINING_DATA]
        labels = np.array([CATEGORY_INDEX[c] for _, c in TRAINING_DATA])

        self._build_model()

        # Adapt vectorizer to the training vocabulary
        self.vectorizer.adapt(texts)

        # Convert to dataset for training
        dataset = tf.data.Dataset.from_tensor_slices(
            (tf.expand_dims(texts, -1), labels)
        ).shuffle(len(texts)).batch(8)

        self.model.fit(dataset, epochs=30, verbose=0)
        self._is_trained = True
        logger.info("TensorFlow classifier training complete")

    def save(self, path: str):
        """Save model weights and vectorizer config to disk."""
        os.makedirs(path, exist_ok=True)
        self.model.save(os.path.join(path, "model.keras"))
        # Save vectorizer vocabulary
        vocab = self.vectorizer.get_vocabulary()
        with open(os.path.join(path, "vocab.txt"), "w") as f:
            f.write("\n".join(vocab))
        logger.info(f"Model saved to {path}")

    def load(self, path: str) -> bool:
        """Load a saved model. Returns True if successful."""
        model_path = os.path.join(path, "model.keras")
        vocab_path = os.path.join(path, "vocab.txt")
        if not os.path.exists(model_path):
            return False
        try:
            self.model = keras.models.load_model(model_path)
            with open(vocab_path) as f:
                vocab = f.read().split("\n")
            self.vectorizer = layers.TextVectorization(
                max_tokens=1000, output_mode="int", output_sequence_length=100
            )
            self.vectorizer.set_vocabulary(vocab)
            self._is_trained = True
            logger.info("TensorFlow model loaded from disk")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False

    def predict(self, text: str) -> tuple[str, float]:
        """
        Classify a support message.
        Returns (category, confidence_score).
        """
        if not self._is_trained:
            logger.warning("Model not trained — returning GENERAL fallback")
            return "GENERAL", 0.0

        inp = tf.expand_dims([text], -1)
        probs = self.model.predict(inp, verbose=0)[0]
        idx = int(np.argmax(probs))
        confidence = float(probs[idx])
        category = INDEX_CATEGORY[idx]
        logger.info(f"TF classify: '{text[:40]}...' → {category} ({confidence:.2%})")
        return category, confidence

    def get_embedding(self, text: str) -> list[float]:
        """
        Extract 384-dimensional embedding for Pinecone storage.
        Uses the output of the penultimate Dense layer.
        Padded/truncated to exactly 384 dims to match Pinecone index.
        """
        if not self._is_trained:
            return [0.0] * 384

        # Build embedding extractor (up to GlobalAveragePooling output)
        embedding_model = keras.Model(
            inputs=self.model.input,
            outputs=self.model.layers[-3].output,  # GlobalAveragePooling output
        )
        inp = tf.expand_dims([text], -1)
        embedding = embedding_model.predict(inp, verbose=0)[0]

        # Pad or truncate to 384 dims (Pinecone index dimension)
        embedding = list(embedding)
        if len(embedding) < 384:
            embedding = embedding + [0.0] * (384 - len(embedding))
        else:
            embedding = embedding[:384]
        return embedding


# Module-level singleton — loaded once at startup
classifier = TicketClassifier()


async def init_classifier():
    """Load saved model if exists, otherwise train and save."""
    path = settings.model_path
    if not classifier.load(path):
        logger.info("No saved model found — training from scratch")
        classifier.train()
        classifier.save(path)


def classify_ticket(text: str) -> tuple[str, float]:
    return classifier.predict(text)


def get_text_embedding(text: str) -> list[float]:
    return classifier.get_embedding(text)
