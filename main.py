import cv2
import numpy as np
import os

def process_image(img):
    img_disp = img.copy()
    img_disp = cv2.resize(img_disp, (1200, 800))
    img = cv2.resize(img, (1200, 800))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)
    
    sobel_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    sobel_x = np.absolute(sobel_x)
    (min_val, max_val) = (np.min(sobel_x), np.max(sobel_x))
    sobel_x = (255 * ((sobel_x - min_val) / (max_val - min_val))).astype("uint8")
    
    sobel_x = cv2.GaussianBlur(sobel_x, (5, 5), 0)
    sobel_x = cv2.morphologyEx(sobel_x, cv2.MORPH_CLOSE, rect_kernel)
    _, thresh = cv2.threshold(sobel_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    
    sq_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    candidate_blob = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, sq_kernel)
    candidate_blob = cv2.erode(candidate_blob, None, iterations=2)
    candidate_blob = cv2.dilate(candidate_blob, None, iterations=2)
    
    cnts, _ = cv2.findContours(candidate_blob.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:10]
    
    best_plate = None
    for c in cnts:
        (x, y, w, h) = cv2.boundingRect(c)
        ar = w / float(h)
        if 1.1 < ar < 5.0 and w > 40 and h > 15:
            best_plate = img[y:y+h, x:x+w]
            cv2.rectangle(img_disp, (x, y), (x+w, y+h), (0, 255, 0), 3)
            break

    return best_plate, img_disp

if __name__ == "__main__":
    img = cv2.imread("images.jpg")
    if img is not None:
        plate, output = process_image(img)
        if plate is not None:
            cv2.imwrite("debug_plate.jpg", plate)
            print("Plate detected and saved to debug_plate.jpg")
        else:
            print("No plate detected")
        cv2.imwrite("debug_output.jpg", output)
    else:
        print("Image images.jpg not found")
