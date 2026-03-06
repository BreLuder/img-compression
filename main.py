import os
import cv2
import numpy as np
from scipy.linalg import svd
from engine_image_compression import (gray_image_compression,
					gray_image_reconstruction,
					RGB_Compression,
					RGB_Reconstruction)
folder_path = "./images/"

#Eagle Gray Image----------------------
gray_img_path = os.path.join(folder_path, "eagle.png")
gray_img = cv2.imread(gray_img_path, cv2.IMREAD_GRAYSCALE)

k=24
U, S, V = gray_image_compression(gray_img, k)
gray_img_recon = gray_image_reconstruction(U,S,V)

file_name = "GrayImgRecon" +"_" + str(k) + ".png"
file_path = os.path.join(folder_path, file_name)
cv2.imwrite(file_path, gray_img_recon)


#Colosseo RGB Image--------------
rgb_img_path = os.path.join(folder_path, "Colosseo.png")
rgb_img = cv2.imread(rgb_img_path, cv2.IMREAD_COLOR)
rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB) # Add this

ranks = [20, 20, 3]
core, recon = RGB_Compression(rgb_img, ranks)
rgb_img_recon = RGB_Reconstruction(recon)
to_save = cv2.cvtColor(rgb_img_recon, cv2.COLOR_RGB2BGR) # Convert back

rgb_file_name = "RGBImgRecon" +"_"+ str(ranks[0]) + "_" + str(ranks[1]) + ".png"
rgb_file_path = os.path.join(folder_path, rgb_file_name)
cv2.imwrite(rgb_file_path, to_save)