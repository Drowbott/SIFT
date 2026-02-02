import cv2 as cv
import numpy as np
import shutil
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import combinations


image_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

def over_lap_check(folder_path, output_folder, match_threshold=30):
    # root = 'C://Users//DanielRowbottom//Desktop//siftImageTest//good_image_matches'

    sift = cv.SIFT_create()
    img_desc = {}
    img_paths = {}
    img_kp_count = {}


    bf = cv.BFMatcher()


    Path(output_folder).mkdir(exist_ok=True)
    
    for file_path in Path(folder_path).glob('*'):
        if file_path.suffix.lower() in image_exts:
            img = cv.imread(str(file_path))
            if img is None:
                print(f'Could not read image {file_path.name}. Skipped')
                continue
                
            imgGray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            kp, desc = sift.detectAndCompute(imgGray, None)

            if desc is not None:
                img_desc[file_path.name] = desc
                img_kp_count[file_path.name] = len(kp)
                img_paths[file_path.name] = file_path

            else:
                print(f'No keypoints found in {file_path.name}. Skipped.')
    
    matched_imgs = set()


    for (name1, desc1), (name2, desc2) in combinations(img_desc.items(), 2):
        matches = bf.knnMatch(desc1, desc2, k=2)

        good_matches = []
        for m, n in matches:
            if m.distance < 0.8 *n.distance:
                good_matches.append(m)

        kp_min = min(img_kp_count[name1], img_kp_count[name2])
        overlap_ratio = len(good_matches) / kp_min
        if 0.4 <= overlap_ratio <= 0.5:
            print(
                f'Overlap {overlap_ratio:.2%} between {name1} and {name2} '
                f'({len(good_matches)} matches)'
            )
            matched_imgs.add(name1)
            matched_imgs.add(name2)


    for name in matched_imgs:
        src = img_paths[name]
        dst = f'{output_folder}//{name}'
        shutil.copy2(src, dst)




if __name__ == "__main__":
    over_lap_check(
        folder_path="C://Users//DanielRowbottom//Desktop//siftImageTest//multiple_images",
        output_folder="C://Users//DanielRowbottom//Desktop//siftImageTest//good_image_matches",
        match_threshold=300
    )
