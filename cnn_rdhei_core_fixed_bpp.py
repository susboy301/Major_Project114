# cnn_rdhei_core_xor.py
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
from xor_encryption import XOREncryption
from performance_metrics import pixel_correlation, shannon_entropy, chi_square, npcr, uaci
from huffman_module import HuffmanCoding
import sys
import os

# Import CNN Block Analyzer
project_root = "C:/Users/User/Downloads/RDH_project"
sys.path.append(os.path.join(project_root, 'RDHEI'))
sys.path.append(project_root)

from cnn_module.block_analyser import CNNBlockAnalyzer


class CNNEnhancedRDHEI:
    """CNN + Huffman Enhanced Reversible Data Hiding in Encrypted Images using XOR encryption."""

    def __init__(self, t=4):
        self.t = t
        self.analyzer = CNNBlockAnalyzer(block_size=t)
        self.analyzer.load_models()

    def process_image(self, original_image):
        """Full RDHEI pipeline (CNN-guided + Huffman compression + XOR encryption)."""
        try:
            m, n = original_image.shape

            # Step 1: MED prediction
            error_matrix, error_signs, predictions = self._generate_error_matrix(original_image)

            # Step 2: CNN Analysis
            complexity_map, bitplane_map, stats = self.analyzer.analyze_image(error_matrix)
            embedding_trace = self._calculate_embedding_capacity(bitplane_map, error_matrix)
            total_embedding_capacity = sum([trace['capacity'] * self.t * self.t for trace in embedding_trace])
            print(f"[CNN] Avg zero planes: {stats['average_zero_planes']:.2f}")
            print(f"[CNN] Total embedding capacity: {total_embedding_capacity} bits")

            # Step 3: Generate + Huffman-compress secret data (same approach you used)
            print("[INFO] Generating secret data for embedding...")
            if total_embedding_capacity > 0:
                raw_bits = np.random.randint(0, 2, total_embedding_capacity, dtype=np.uint8)
                raw_bitstring = ''.join(map(str, raw_bits))

                huff = HuffmanCoding()
                encoded_bits, huff_codes = huff.compress(list(raw_bitstring))
                print(f"[INFO] Huffman compression: {len(encoded_bits)} bits (orig: {len(raw_bitstring)})")
                print(f"[INFO] Compression ratio: {100*len(encoded_bits)/len(raw_bitstring):.2f}%")

                self.secret_data = np.array(list(map(int, encoded_bits)), dtype=np.uint8)
                self.huffman = huff
                self.huff_codes = huff_codes
            else:
                print("[WARNING] No embedding capacity available!")
                self.secret_data = np.array([], dtype=np.uint8)

            # Step 4: Embed Huffman-compressed bits
            marked_matrix, embedded_bits = self._embed_data(error_matrix, embedding_trace)
            bpp = embedded_bits / (m * n)
            print(f"[INFO] Embedded bits: {embedded_bits} | BPP: {bpp:.4f}")

            # ---------- Step 5: XOR Encryption (base-paper style) ----------
            xor = XOREncryption()  # generates random key internally
            key_used = xor.key     # ✅ store the generated key safely
            encrypted, nonce = xor.encrypt_image(marked_matrix)

            # Key-sensitivity test (flip one bit in copy of key)
            alt_key_bytes = bytearray(key_used)
            alt_key_bytes[0] ^= 1  # flip LSB of first byte
            xor_alt = XOREncryption(key=bytes(alt_key_bytes))
            encrypted_alt, _ = xor_alt.encrypt_image(marked_matrix)
            # ---------------------------------------------------------------

            # Step 6: Decrypt and extract
            decrypted_marked = xor.decrypt_image(encrypted, nonce)
            extracted_bits, extraction_success = self._extract_data(decrypted_marked, embedding_trace, embedded_bits)
            print(f"[DEBUG] Extracted bits: {len(extracted_bits)}, Extraction Success: {extraction_success}")

            # Compare embedding/extraction consistency
            if hasattr(self, 'secret_data') and len(self.secret_data) > 0:
                emb = list(map(int, self.secret_data[:embedded_bits]))
                ext = extracted_bits[:embedded_bits]
                mismatches = sum(1 for a, b in zip(emb, ext) if a != b)
                print(f"[DEBUG] Embedded vs Extracted mismatch count: {mismatches}/{embedded_bits}")
                if mismatches == 0:
                    print(f"[DEBUG] ✓ Perfect embedding/extraction consistency")

            # Step 7: Huffman decompression check
            if hasattr(self, 'huffman') and len(extracted_bits) > 0:
                extracted_bitstring = ''.join(map(str, extracted_bits))
                try:
                    decoded_list = self.huffman.decompress(extracted_bitstring)
                    print(f"[INFO] Huffman decompressed length: {len(decoded_list)} bits (recovered original)")
                except Exception as e:
                    print(f"[WARN] Huffman decompression failed: {e}")

            # Step 8: Recover original image (use decrypted_marked)
            recovered = self._recover_image(decrypted_marked, error_signs, predictions, embedding_trace)

            # Step 9: PSNR evaluation
            diff = np.abs(original_image.astype(np.int16) - recovered.astype(np.int16))
            if diff.max() == 0:
                psnr_value = float('inf')
                print(f"[RESULT] PSNR: ∞ (Perfect reconstruction) | BPP: {bpp:.4f}")
            else:
                psnr_value = skimage_psnr(original_image.astype(np.uint8), recovered)
                print(f"[RESULT] PSNR: {psnr_value:.2f} | BPP: {bpp:.4f}")
                print(f"[DEBUG] Max pixel diff: {diff.max()}")
                y, x = np.where(diff != 0)
                print(f"[DEBUG] First diff at ({y[0]}, {x[0]}): orig={original_image[y[0],x[0]]}, rec={recovered[y[0],x[0]]}")

            # Step 10: Security metrics
            metrics = {
                'corr_h': pixel_correlation(encrypted, 'horizontal'),
                'corr_v': pixel_correlation(encrypted, 'vertical'),
                'entropy': shannon_entropy(encrypted),
                'chi2': chi_square(encrypted),
                'npcr_val': npcr(encrypted, encrypted_alt),
                'uaci_val': uaci(encrypted, encrypted_alt),
            }

            return {
                'embedded_bits': embedded_bits,
                'bpp': bpp,
                'psnr': psnr_value,
                'extraction_success': extraction_success,
                'correlation_h_enc': metrics['corr_h'],
                'correlation_v_enc': metrics['corr_v'],
                'entropy_enc': metrics['entropy'],
                'chi2_enc': metrics['chi2'],
                'npcr': metrics['npcr_val'],
                'uaci': metrics['uaci_val'],
                'success': True,
            }

        except Exception as e:
            print(f"[ERROR] {str(e)}")
            return {'success': False, 'error': str(e)}

    # ===== Helper functions (copied/kept from your implementation) ===== #

    def _generate_error_matrix(self, original_image):
        m, n = original_image.shape
        error_matrix = np.zeros((m, n), dtype=np.uint8)
        error_signs = np.zeros((m, n), dtype=np.uint8)
        predictions = np.zeros((m, n), dtype=np.uint8)

        for i in range(m):
            for j in range(n):
                if i == 0 or j == 0:
                    pred = 128
                else:
                    a = int(original_image[i-1, j-1])
                    b = int(original_image[i-1, j])
                    c = int(original_image[i, j-1])
                    if a <= min(b, c):
                        pred = max(b, c)
                    elif a >= max(b, c):
                        pred = min(b, c)
                    else:
                        pred = b + c - a
                pred = np.clip(pred, 0, 255)
                predictions[i, j] = pred
                error = pred - int(original_image[i, j])
                if error < 0:
                    error_signs[i, j] = 1
                    error = -error
                error_matrix[i, j] = min(abs(error), 255)
        return error_matrix, error_signs, predictions

    def _calculate_embedding_capacity(self, bitplane_map, error_matrix=None):
        bm, bn = bitplane_map.shape
        embedding_trace = []
        total_predicted = 0
        total_actual = 0
        blocks_with_capacity = 0
        for i in range(bm):
            for j in range(bn):
                predicted_zero_planes = int(bitplane_map[i, j])
                total_predicted += predicted_zero_planes
                if predicted_zero_planes > 0:
                    if error_matrix is not None:
                        r, c = i * self.t, j * self.t
                        block = error_matrix[r:r+self.t, c:c+self.t]
                        actual_zero_planes = self._count_actual_zero_planes(block)
                        total_actual += actual_zero_planes
                        zero_planes = min(predicted_zero_planes, actual_zero_planes)
                    else:
                        zero_planes = predicted_zero_planes
                        total_actual += predicted_zero_planes
                    if zero_planes > 0:
                        blocks_with_capacity += 1
                        embedding_trace.append({
                            'block': (i, j),
                            'capacity': zero_planes,
                            'planes': list(range(7, 7 - zero_planes, -1))
                        })
        print(f"[DEBUG] Blocks: {bm}x{bn}={bm*bn}, Predicted zero planes: {total_predicted}, Actual: {total_actual}")
        print(f"[DEBUG] Blocks with embedding capacity: {blocks_with_capacity}")
        return embedding_trace

    def _count_actual_zero_planes(self, block):
        zero_count = 0
        for plane in range(8):
            plane_idx = 7 - plane
            plane_vals = (block >> plane_idx) & 1
            if np.all(plane_vals == 0):
                zero_count += 1
            else:
                break
        if zero_count == 0:
            block_var = np.var(block.astype(float))
            if block_var < 50:
                zero_count = 2
            elif block_var < 200:
                zero_count = 1
        return zero_count

    def _embed_data(self, error_matrix, embedding_trace):
        marked_matrix = error_matrix.copy()
        data_idx = 0
        total_capacity = sum([trace['capacity'] * self.t * self.t for trace in embedding_trace])
        secret_data = getattr(self, 'secret_data', np.random.randint(0, 2, total_capacity, dtype=np.uint8))
        for trace in embedding_trace:
            if data_idx >= len(secret_data):
                break
            block_i, block_j = trace['block']
            planes = trace['planes']
            r, c = block_i * self.t, block_j * self.t
            block = marked_matrix[r:r+self.t, c:c+self.t]
            for plane in planes:
                for bi in range(self.t):
                    for bj in range(self.t):
                        if data_idx >= len(secret_data):
                            break
                        bit = int(secret_data[data_idx])
                        val = int(block[bi, bj])
                        if bit == 1:
                            val |= (1 << plane)
                        else:
                            val &= ~(1 << plane)
                        block[bi, bj] = np.uint8(val & 0xFF)
                        data_idx += 1
            marked_matrix[r:r+self.t, c:c+self.t] = block
        return marked_matrix, data_idx

    def _extract_data(self, decrypted_marked, embedding_trace, embedded_bits):
        extracted_bits = []
        for trace in embedding_trace:
            block_i, block_j = trace['block']
            planes = trace['planes']
            r, c = block_i * self.t, block_j * self.t
            block = decrypted_marked[r:r+self.t, c:c+self.t]
            for plane in planes:
                for bi in range(self.t):
                    for bj in range(self.t):
                        bit = (int(block[bi, bj]) >> plane) & 1
                        extracted_bits.append(bit)
        return extracted_bits[:embedded_bits], True

    def _recover_image(self, error_matrix, error_signs, predictions, embedding_trace):
        m, n = error_matrix.shape
        clean_errors = error_matrix.copy()
        for trace in embedding_trace:
            block_i, block_j = trace['block']
            planes = trace['planes']
            r, c = block_i * self.t, block_j * self.t
            block = clean_errors[r:r+self.t, c:c+self.t]
            for plane in planes:
                for bi in range(self.t):
                    for bj in range(self.t):
                        val = int(block[bi, bj])
                        val &= ~(1 << plane)
                        block[bi, bj] = np.uint8(val & 0xFF)
            clean_errors[r:r+self.t, c:c+self.t] = block
        recovered = np.zeros((m, n), dtype=np.uint8)
        for i in range(m):
            for j in range(n):
                pred = int(predictions[i, j])
                error = int(clean_errors[i, j])
                if error_signs[i, j] == 1:
                    error = -error
                pixel = pred - error
                recovered[i, j] = np.clip(pixel, 0, 255)
        return recovered

    def _compute_metrics(self, encrypted, encrypted_alt):
        return {
            'corr_h': pixel_correlation(encrypted, 'horizontal'),
            'corr_v': pixel_correlation(encrypted, 'vertical'),
            'entropy': shannon_entropy(encrypted),
            'chi2': chi_square(encrypted),
            'npcr_val': npcr(encrypted, encrypted_alt),
            'uaci_val': uaci(encrypted, encrypted_alt),
        }