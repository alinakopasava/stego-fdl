import os
import cv2
import numpy as np
from tqdm import tqdm


def apply_lsb_05_payload(image_path, output_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return False


    probability_mask = np.random.rand(*img.shape)
    embed_mask = probability_mask < 0.5

    message_bits = np.random.randint(0, 2, img.shape, dtype=np.uint8)

    stego_img = img.copy()

    stego_img[embed_mask] = (img[embed_mask] & 0xFE) | message_bits[embed_mask]

    cv2.imwrite(output_path, stego_img)
    return True


BASE_DIR = r"C:\Studies\steganalysis-fdl\data\my_dataset"
COVER_DIR = os.path.join(BASE_DIR, "cover")
STEGO_DIR = os.path.join(BASE_DIR, "stego")

if not os.path.exists(STEGO_DIR):
    os.makedirs(STEGO_DIR)

images = [f for f in os.listdir(COVER_DIR) if f.endswith('.jpg')]

for img_name in tqdm(images):
    input_path = os.path.join(COVER_DIR, img_name)
    output_name = img_name.replace('.jpg', '.png')
    output_path = os.path.join(STEGO_DIR, output_name)
    apply_lsb_05_payload(input_path, output_path)