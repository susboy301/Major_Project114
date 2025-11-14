# xor_encryption.py
import os
import hashlib
import numpy as np

class XOREncryption:
    """
    XOR-based encryption that emulates base-paper style:
    - key: random bytes (default 32 bytes)
    - nonce: random bytes (default 8 bytes)
    - derive a PRNG seed from key+nonce via sha256 -> create a keystream using numpy RandomState
    - encrypt/decrypt = image XOR keystream
    """

    def __init__(self, key: bytes = None):
        if key is None:
            self.key = os.urandom(32)
        else:
            if isinstance(key, str):
                self.key = key.encode('utf-8')
            else:
                # accept bytes/bytearray
                self.key = bytes(key)

    @staticmethod
    def _derive_seed(key: bytes, nonce: bytes) -> int:
        # derive a deterministic 32-bit integer seed from key+nonce
        h = hashlib.sha256(key + nonce).digest()
        return int.from_bytes(h[:4], byteorder='big', signed=False)

    @staticmethod
    def _keystream_for_shape(seed: int, shape):
        # produce a uint8 keystream matrix with numpy RandomState (deterministic from seed)
        rng = np.random.RandomState(seed)
        arr = rng.randint(0, 256, size=shape, dtype=np.uint8)
        return arr

    def encrypt_image(self, image: np.ndarray):
        """
        image: numpy array (H, W) dtype uint8
        returns: encrypted_array (H, W) dtype uint8, nonce (bytes)
        """
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        nonce = os.urandom(8)
        seed = self._derive_seed(self.key, nonce)
        ks = self._keystream_for_shape(seed, image.shape)
        encrypted = np.bitwise_xor(image, ks)
        return encrypted, nonce

    def decrypt_image(self, encrypted_image: np.ndarray, nonce: bytes):
        """
        encrypted_image: numpy array (H, W) dtype uint8
        nonce: bytes (8)
        returns: decrypted numpy array (H, W) dtype uint8
        """
        if encrypted_image.dtype != np.uint8:
            encrypted_image = encrypted_image.astype(np.uint8)
        seed = self._derive_seed(self.key, nonce)
        ks = self._keystream_for_shape(seed, encrypted_image.shape)
        decrypted = np.bitwise_xor(encrypted_image, ks)
        return decrypted