import random
from pathlib import Path
import cv2
import numpy as np


# =========================
# Aggressive Config for Challenging Scenes
# =========================
CFG = {
    # Preprocessing - daha agresif normalizasyon
    "use_clahe": True,
    "clahe_clip": 3.0,           # 1.5'ten 3.0'a - daha agresif
    "clahe_grid": (4, 4),        # Daha küçük grid - local detail
    "blur_ksize": 3,             # 5'ten 3'e - daha az blur
    
    # White boost - özellikle soluk çizgiler için
    "white_boost_enabled": True,
    "white_boost_percentile": 85,  # Top %15 bright pixels
    
    # Color detection - daha toleranslı
    "color_morph_ksize": 5,      # 3'ten 5'e
    "color_dilate_iter": 2,      # Çizgileri kalınlaştır
    
    # Gradient
    "sobel_ksize": 3,
    "sobel_weight": 0.3,         # Color'a daha fazla ağırlık
    
    # Canny - daha hassas
    "canny_low": 30,             # 50'den 30'a
    "canny_high": 100,           # 150'den 100'e
    
    # Morphology - daha agresif
    "morph_ksize": 5,            # 3'ten 5'e
    "morph_close_it": 2,         # 1'den 2'ye
    "morph_dilate_it": 1,        # Yeni: kenarları kalınlaştır
    
    # Hough - çok daha esnek
    "hough_threshold": 20,       # 30'dan 20'ye
    "hough_min_len_ratio": 0.02, # 0.03'ten 0.02'ye - daha kısa çizgiler
    "hough_max_gap_ratio": 0.02, # Daha toleranslı gap
    
    # Lane fitting
    "min_slope": 0.35,           # 0.4'ten 0.35'e - daha esnek
    "max_slope": 3.0,            # 2.5'ten 3.0'a
    "min_segments": 2,           # En az 2 segment yeterli
}

# ROI - daha geniş ama makul
CROP_TOP_RATIO = 0.00
CROP_BOTTOM_RATIO = 0.93


# =========================
# Geniş ama odaklanmış ROI
# =========================
def get_roi_vertices(w, h) -> np.ndarray:
    """Daha geniş ROI - motor/araç engellerini tolere et"""
    y_top = int(h * 0.55)      # Daha yukarı (0.65'ten 0.55'e)
    return np.array([[
        (int(w * 0.05), h - 1),   # Sol alt - çok dışa
        (int(w * 0.40), y_top),   # Sol üst
        (int(w * 0.60), y_top),   # Sağ üst
        (int(w * 0.95), h - 1),   # Sağ alt - çok dışa
    ]], dtype=np.int32)


# =========================
# White Boost (soluk çizgiler için)
# =========================
def boost_white_lines(gray: np.ndarray, percentile: int = 85) -> np.ndarray:
    """
    En parlak pikselleri öne çıkar - soluk beyaz çizgiler için.
    """
    threshold = np.percentile(gray, percentile)
    boosted = gray.copy().astype(np.float32)
    
    # Threshold üstü pikselleri güçlendir
    mask = gray > threshold
    boosted[mask] = np.minimum(255, boosted[mask] * 1.3)
    
    return boosted.astype(np.uint8)


# =========================
# Aggressive Color Mask
# =========================
def lane_color_mask(bgr: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Daha geniş toleranslı renk maskeleme + morfoloji
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hls = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)
    
    # White detection - çok geniş
    # HLS: L (lightness) yüksek, S düşük-orta
    white_hls = cv2.inRange(hls, (0, 150, 0), (179, 255, 100))
    
    # HSV: V yüksek, S çok düşük
    white_hsv = cv2.inRange(hsv, (0, 0, 180), (179, 60, 255))
    
    # LAB: L yüksek (parlak)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    white_lab = cv2.inRange(lab, (180, 0, 0), (255, 130, 130))
    
    white = cv2.bitwise_or(white_hls, white_hsv)
    white = cv2.bitwise_or(white, white_lab)
    
    # Yellow detection - geniş
    yellow = cv2.inRange(hsv, (10, 60, 80), (40, 255, 255))
    
    # Combine
    combined = cv2.bitwise_or(white, yellow)
    
    # Aggressive morphology
    k = cv2.getStructuringElement(
        cv2.MORPH_RECT, 
        (cfg["color_morph_ksize"], cfg["color_morph_ksize"])
    )
    
    # Close gaps
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k, iterations=2)
    
    # Dilate to thicken
    combined = cv2.dilate(combined, k, iterations=cfg["color_dilate_iter"])
    
    return combined


# =========================
# Directional Sobel
# =========================
def directional_sobel(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Sobel gradyan - dikey kenarları öne çıkar
    """
    # X ve Y gradyanları
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    
    # Magnitude
    mag = np.sqrt(sobelx**2 + sobely**2)
    
    # Direction (lane lines typically ~45-90 degrees)
    angle = np.abs(np.arctan2(sobely, sobelx))
    
    # Filter by direction (keep vertical-ish edges)
    dir_mask = (angle > np.pi/6) & (angle < 5*np.pi/6)  # 30-150 degrees
    
    mag[~dir_mask] = 0
    
    # Normalize
    if mag.max() > 0:
        mag = np.uint8(255 * mag / mag.max())
    else:
        mag = np.zeros_like(gray)
    
    return mag


# =========================
# Improved Lane Fitting
# =========================
def fit_lane_from_segments(lines, w, h, cfg):
    """
    Daha toleranslı ve robust fitting
    """
    if lines is None or len(lines) == 0:
        return None, None
    
    left_lines = []
    right_lines = []
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        
        # Length check
        length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        if length < 15:  # Daha kısa çizgilere izin ver
            continue
        
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) < 0.1:
            continue
        
        slope = dy / float(dx)
        
        # Slope filter - daha geniş
        if not (cfg["min_slope"] < abs(slope) < cfg["max_slope"]):
            continue
        
        # Position filter - daha esnek
        if max(y1, y2) < h * 0.50:  # 0.60'tan 0.50'ye
            continue
        
        # Classify as left or right
        mid_x = w * 0.5
        avg_x = (x1 + x2) / 2.0
        
        if slope < 0 and avg_x < w * 0.60:  # Sol taraf biraz sağa
            left_lines.append((x1, y1, x2, y2, length, slope))
        elif slope > 0 and avg_x > w * 0.40:  # Sağ taraf biraz sola
            right_lines.append((x1, y1, x2, y2, length, slope))
    
    def weighted_fit(lines):
        """Uzunluğa göre ağırlıklı fit"""
        if len(lines) < cfg["min_segments"]:
            return None
        
        # Extract points and weights
        points = []
        weights = []
        
        for x1, y1, x2, y2, length, slope in lines:
            points.extend([(x1, y1), (x2, y2)])
            weights.extend([length, length])  # Length as weight
        
        if len(points) < 4:
            return None
        
        xs = np.array([p[0] for p in points])
        ys = np.array([p[1] for p in points])
        ws = np.array(weights)
        
        # Weighted polyfit
        try:
            coeffs = np.polyfit(xs, ys, 1, w=ws)
        except:
            return None
        
        m, b = coeffs
        
        # Extrapolate
        y_bottom = int(h * 0.99)
        y_top = int(h * 0.55)
        
        if abs(m) < 1e-6:
            return None
        
        x_bottom = int((y_bottom - b) / m)
        x_top = int((y_top - b) / m)
        
        # Boundary check
        x_bottom = max(0, min(w - 1, x_bottom))
        x_top = max(0, min(w - 1, x_top))
        
        # Sanity check - çizgi çok yamuk olmasın
        if abs(x_bottom - x_top) < 20 or abs(x_bottom - x_top) > w * 0.8:
            return None
        
        return (x_bottom, y_bottom, x_top, y_top)
    
    left_lane = weighted_fit(left_lines)
    right_lane = weighted_fit(right_lines)
    
    return left_lane, right_lane


# =========================
# Main Pipeline
# =========================
def lane_pipeline(frame_bgr: np.ndarray, cfg: dict = CFG):
    """
    Agresif, challenging scenes için optimize edilmiş
    """
    h, w = frame_bgr.shape[:2]
    
    # --- Crop ---
    top = int(h * CROP_TOP_RATIO)
    bottom = int(h * CROP_BOTTOM_RATIO)
    src = frame_bgr[top:bottom, :]
    ch, cw = src.shape[:2]
    
    # --- Step 1: Gray + Aggressive CLAHE ---
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    
    if cfg["use_clahe"]:
        clahe = cv2.createCLAHE(
            clipLimit=cfg["clahe_clip"],
            tileGridSize=cfg["clahe_grid"]
        )
        gray = clahe.apply(gray)
    
    # --- Step 2: White Boost ---
    if cfg["white_boost_enabled"]:
        gray_boosted = boost_white_lines(gray, cfg["white_boost_percentile"])
    else:
        gray_boosted = gray
    
    # --- Step 3: Minimal Blur ---
    blurred = cv2.GaussianBlur(gray_boosted, (cfg["blur_ksize"], cfg["blur_ksize"]), 0)
    
    # --- Step 4: Aggressive Color Mask ---
    color_mask = lane_color_mask(src, cfg)
    
    # --- Step 5: Directional Sobel ---
    sobel = directional_sobel(blurred, cfg["sobel_ksize"])
    
    # --- Step 6: Weighted Combination ---
    # Color dominant (70%), Sobel supportive (30%)
    combined = cv2.addWeighted(
        color_mask, 0.7,
        sobel, cfg["sobel_weight"],
        0
    )
    
    # --- Step 7: Adaptive Canny ---
    edges = cv2.Canny(combined, cfg["canny_low"], cfg["canny_high"])
    
    # --- Step 8: ROI ---
    roi_mask = np.zeros_like(edges)
    cv2.fillPoly(roi_mask, get_roi_vertices(cw, ch), 255)
    edges_roi = cv2.bitwise_and(edges, roi_mask)
    
    # --- Step 9: Aggressive Morphology ---
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (cfg["morph_ksize"], cfg["morph_ksize"])
    )
    
    # Close gaps
    edges_closed = cv2.morphologyEx(
        edges_roi, 
        cv2.MORPH_CLOSE, 
        kernel,
        iterations=cfg["morph_close_it"]
    )
    
    # Dilate to thicken
    edges_thick = cv2.dilate(
        edges_closed,
        kernel,
        iterations=cfg["morph_dilate_it"]
    )
    
    # --- Step 10: Hough Lines ---
    diag = np.sqrt(cw**2 + ch**2)
    lines = cv2.HoughLinesP(
        edges_thick,
        rho=1,
        theta=np.pi / 180,
        threshold=cfg["hough_threshold"],
        minLineLength=int(cfg["hough_min_len_ratio"] * diag),
        maxLineGap=int(cfg["hough_max_gap_ratio"] * diag)
    )
    
    # --- Step 11: Fit Lanes ---
    left_lane, right_lane = fit_lane_from_segments(lines, cw, ch, cfg)
    
    # --- Visualization ---
    output = src.copy()
    line_img = np.zeros_like(src)
    
    # Draw all Hough segments (thin blue - for debug)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_img, (x1, y1), (x2, y2), (255, 100, 100), 1)
    
    # Draw fitted lanes (thick yellow)
    lanes_found = 0
    for lane in [left_lane, right_lane]:
        if lane is not None:
            lanes_found += 1
            cv2.line(
                line_img,
                (lane[0], lane[1]),
                (lane[2], lane[3]),
                (0, 255, 255),
                10
            )
    
    # Draw lane area if both found
    if left_lane is not None and right_lane is not None:
        pts = np.array([
            [left_lane[0], left_lane[1]],
            [left_lane[2], left_lane[3]],
            [right_lane[2], right_lane[3]],
            [right_lane[0], right_lane[1]]
        ], dtype=np.int32)
        
        overlay = src.copy()
        cv2.fillPoly(overlay, [pts], (0, 255, 100))
        output = cv2.addWeighted(output, 0.7, overlay, 0.3, 0)
    
    # Blend
    output = cv2.addWeighted(output, 1.0, line_img, 0.8, 0)
    
    # Add status text
    status = f"Lanes: {lanes_found}/2"
    if lanes_found == 0:
        color = (0, 0, 255)  # Red
    elif lanes_found == 1:
        color = (0, 165, 255)  # Orange
    else:
        color = (0, 255, 0)  # Green
    
    cv2.putText(output, status, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    
    # Debug steps
    steps = {
        "01_gray": gray,
        "02_gray_boosted": gray_boosted,
        "03_blurred": blurred,
        "04_color_mask": color_mask,
        "05_sobel": sobel,
        "06_combined": combined,
        "07_edges": edges,
        "08_edges_roi": edges_roi,
        "09_edges_closed": edges_closed,
        "10_edges_thick": edges_thick,
        "11_hough_segments": line_img,
        "roi_mask": roi_mask,
    }
    
    return output, steps, (left_lane, right_lane)


# =========================
# Process and Save
# =========================
def process_single_image(input_path, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    img = cv2.imread(str(input_path))
    if img is None:
        print(f"Could not read: {input_path}")
        return
    
    print(f"\n{'='*60}")
    print(f"Processing: {Path(input_path).name}")
    print(f"{'='*60}")
    
    result, steps, lanes = lane_pipeline(img, CFG)
    
    # Save all steps
    cv2.imwrite(str(out / "00_original.png"), img)
    
    for name, img_step in steps.items():
        if img_step is not None:
            filename = f"{name}.png"
            cv2.imwrite(str(out / filename), img_step)
    
    cv2.imwrite(str(out / "99_final_result.png"), result)
    
    # ROI visualization on original
    roi_vis = img.copy()
    h, w = roi_vis.shape[:2]
    top = int(h * CROP_TOP_RATIO)
    bottom = int(h * CROP_BOTTOM_RATIO)
    crop_h = bottom - top
    
    vertices = get_roi_vertices(w, crop_h)
    vertices_shifted = vertices + np.array([0, top])
    cv2.polylines(roi_vis, vertices_shifted, True, (0, 255, 0), 3)
    cv2.imwrite(str(out / "00_roi_visualization.png"), roi_vis)
    
    # Status
    print(f"\n Saved to: {out}")
    print(f"  Left lane:  {'Found' if lanes[0] else 'Not found'}")
    print(f"  Right lane: {'Found' if lanes[1] else 'Not found'}")
    
    if lanes[0] and lanes[1]:
        print(f"  Status: Both lanes detected!")
    elif lanes[0] or lanes[1]:
        print(f"  Status: Partial detection")
    else:
        print(f"  Status: No lanes detected")


# =========================
# Batch Processing
# =========================
def process_directory(images_dir, output_base_dir):
    """Process all images in directory"""
    img_dir = Path(images_dir)
    files = sorted([p for p in img_dir.iterdir() 
                   if p.suffix.lower() in ['.jpg', '.jpeg', '.png']])
    
    if not files:
        print(f"No images found in {img_dir}")
        return
    
    print(f"\nFound {len(files)} images")
    
    stats = {"both": 0, "partial": 0, "none": 0}
    
    for i, img_path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] Processing: {img_path.name}")
        
        out_dir = Path(output_base_dir) / img_path.stem
        _, _, lanes = lane_pipeline(cv2.imread(str(img_path)), CFG)
        
        if lanes[0] and lanes[1]:
            stats["both"] += 1
        elif lanes[0] or lanes[1]:
            stats["partial"] += 1
        else:
            stats["none"] += 1
    
    # Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Total images: {len(files)}")
    print(f"Both lanes:   {stats['both']} ({stats['both']/len(files)*100:.1f}%)")
    print(f"Partial:      {stats['partial']} ({stats['partial']/len(files)*100:.1f}%)")
    print(f"None:         {stats['none']} ({stats['none']/len(files)*100:.1f}%)")


if __name__ == "__main__":
    IMAGES_DIR = Path("data/images_raw")
    
    if not IMAGES_DIR.exists():
        print(f"Creating directory: {IMAGES_DIR}")
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        print("Please add test images to this directory.")
    else:
        files = [p for p in IMAGES_DIR.iterdir() if p.is_file()]
        
        if not files:
            print(f"No images found in {IMAGES_DIR}")
        else:
            # Process single random image
            sample = random.choice(files)
            process_single_image(sample, "outputs/step_by_step_images/example_3")
            
            # Uncomment to process all:
            # process_directory(IMAGES_DIR, "outputs/batch_processed")