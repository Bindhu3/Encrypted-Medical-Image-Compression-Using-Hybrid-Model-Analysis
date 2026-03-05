import numpy as np
import cv2
import pywt
import tensorflow as tf
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
import matplotlib.pyplot as plt
import os
import json
from cryptography.fernet import Fernet

# -------------------------------
# Encryption / Decryption
# -------------------------------
KEY_FILE = "secret.key"
ENCRYPTED_FILE = "compressed_encrypted.bin"
META_FILE = "compressed_encrypted.meta.json"

def generate_key():
    key = Fernet.generate_key()
    with open(KEY_FILE, "wb") as kf:
        kf.write(key)
    return key

def load_key():
    if not os.path.exists(KEY_FILE):
        return generate_key()
    return open(KEY_FILE, "rb").read()

def encrypt_bytes(data_bytes: bytes, key: bytes) -> bytes:
    f = Fernet(key)
    return f.encrypt(data_bytes)

def decrypt_bytes(encrypted_bytes: bytes, key: bytes) -> bytes:
    f = Fernet(key)
    return f.decrypt(encrypted_bytes)

# -------------------------------
# Image + Compression Functions
# -------------------------------
def load_image(image_path, size=(256, 256)):
    if not os.path.exists(image_path):
        raise FileNotFoundError("Image not found: " + image_path)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, size)
    img = img.astype(np.float32) / 255.0
    return img

def svd_truncate(matrix, k):
    U, S, Vt = np.linalg.svd(matrix, full_matrices=False)
    U_k = U[:, :k]
    S_k = S[:k]
    Vt_k = Vt[:k, :]
    approx = (U_k * S_k) @ Vt_k
    return approx.astype(np.float32)

def decompose_image(image):
    LL, (LH, HL, HH) = pywt.dwt2(image, 'haar')
    return LL, LH, HL, HH

def reconstruct_image(LL, LH, HL, HH, original_shape=None):
    rec = pywt.idwt2((LL, (LH, HL, HH)), 'haar')
    rec = np.clip(rec, 0, 1)
    if original_shape and rec.shape != original_shape:
        rec = rec[:original_shape[0], :original_shape[1]]
    return rec

def build_autoencoder(input_shape=(128, 128, 1)):
    inp = tf.keras.layers.Input(shape=input_shape)
    x = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(inp)
    x = tf.keras.layers.MaxPooling2D(2, padding='same')(x)
    x = tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same')(x)
    encoded = tf.keras.layers.MaxPooling2D(2, padding='same')(x)

    x = tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same')(encoded)
    x = tf.keras.layers.UpSampling2D(2)(x)
    x = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(x)
    x = tf.keras.layers.UpSampling2D(2)(x)
    decoded = tf.keras.layers.Conv2D(1, 3, activation='sigmoid', padding='same')(x)

    model = tf.keras.models.Model(inp, decoded)
    model.compile(optimizer='adam', loss='mse')
    return model

# -------------------------------
# Compression Process
# -------------------------------
def compress_image(image_path):
    image = load_image(image_path)

    LL, LH, HL, HH = decompose_image(image)

    # Keep more singular values to preserve quality
    compressed_LL = svd_truncate(LL, k=100)

    model = build_autoencoder()
    
    # Train autoencoder on actual HH band
    HH_input = HH.reshape(1, HH.shape[0], HH.shape[1], 1)
    model.fit(HH_input, HH_input, epochs=50, verbose=1)
    compressed_HH = model.predict(HH_input, verbose=0).reshape(HH.shape)

    compressed_image = reconstruct_image(compressed_LL, LH, HL, compressed_HH, image.shape)
    return image, compressed_image

# -------------------------------
# Evaluation Metrics
# -------------------------------
def evaluate_compression(original, compressed):
    ps = psnr(original, compressed, data_range=1.0)
    ss = ssim(original, compressed, data_range=1.0)
    return ps, ss

def calculate_mse(original, reconstructed):
    return np.mean((original - reconstructed) ** 2)

# -------------------------------
# Encryption Helpers
# -------------------------------
def save_encrypted_array(array, key):
    arr = array.astype(np.float32)
    b = arr.tobytes()

    encrypted = encrypt_bytes(b, key)

    with open(ENCRYPTED_FILE, "wb") as f:
        f.write(encrypted)

    metadata = {"shape": arr.shape, "dtype": "float32"}
    with open(META_FILE, "w") as mf:
        json.dump(metadata, mf)

    return encrypted

def load_decrypted_array(key):
    with open(ENCRYPTED_FILE, "rb") as f:
        encrypted = f.read()

    with open(META_FILE, "r") as mf:
        meta = json.load(mf)

    decrypted_bytes = decrypt_bytes(encrypted, key)
    arr = np.frombuffer(decrypted_bytes, dtype=np.float32).reshape(meta["shape"])
    return arr

# -------------------------------
# Convert Encrypted Bytes to Displayable Image
# -------------------------------
def encrypted_bytes_to_image(encrypted_data, size=(256,256)):
    arr = np.frombuffer(encrypted_data, dtype=np.uint8)
    arr = np.resize(arr, size)
    arr = arr.astype(np.float32) / 255.0
    return arr

# -------------------------------
# Final Visualization
# -------------------------------
def visualize_all(original, encrypted_img, decrypted):
    plt.figure(figsize=(15,5))

    plt.subplot(1,3,1)
    plt.imshow(original, cmap='gray')
    plt.title("Original Image")
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.imshow(encrypted_img, cmap='gray')
    plt.title("Encrypted Image (visual)")
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.imshow(decrypted, cmap='gray')
    plt.title("Decrypted & Reconstructed Image")
    plt.axis('off')

    plt.show()

# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":

    image_path = r"C:\Users\dell\OneDrive\Desktop\Bindhu\data\bgpd\scan.jpg"

    print("🔹 Compressing image...")
    original, compressed = compress_image(image_path)

    key = load_key()

    print("🔹 Encrypting compressed image...")
    encrypted_data = save_encrypted_array(compressed, key)

    print("🔹 Decrypting...")
    decrypted_image = load_decrypted_array(key)

    print("🔹 Calculating Metrics...")
    ps, ss = evaluate_compression(original, decrypted_image)
    mse = calculate_mse(original, decrypted_image)

    print(f"PSNR: {ps:.4f} dB")
    print(f"SSIM: {ss:.4f}")
    print(f"MSE: {mse:.6f}")

    encrypted_visual = encrypted_bytes_to_image(encrypted_data)

    visualize_all(original, encrypted_visual, decrypted_image)