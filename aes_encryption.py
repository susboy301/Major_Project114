import numpy as np
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
import hashlib

class AESEncryption:
    """AES-256 CTR mode encryption for reversible data hiding."""

    def __init__(self, key=None):
        if key is None:
            self.key = get_random_bytes(32)
        else:
            self.key = hashlib.sha256(key.encode() if isinstance(key, str) else key).digest()

    def encrypt_image(self, image):
        """Encrypt image bytes using AES CTR mode (no padding needed)."""
        data = image.tobytes()
        nonce = get_random_bytes(8)  # 8-byte nonce for PyCryptodome CTR mode
        cipher = AES.new(self.key, AES.MODE_CTR, nonce=nonce)
        encrypted = cipher.encrypt(data)
        encrypted_array = np.frombuffer(encrypted, dtype=np.uint8)
        return encrypted_array.reshape(image.shape), nonce

    def decrypt_image(self, encrypted_image, nonce):
        """Decrypt image bytes using AES CTR mode."""
        encrypted_data = encrypted_image.tobytes()
        cipher = AES.new(self.key, AES.MODE_CTR, nonce=nonce)
        decrypted = cipher.decrypt(encrypted_data)
        decrypted_array = np.frombuffer(decrypted, dtype=np.uint8)
        return decrypted_array.reshape(encrypted_image.shape)
