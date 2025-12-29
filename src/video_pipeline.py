import cv2
from pathlib import Path
import numpy as np
from collections import deque
import traceback
import time

from pipeline import lane_pipeline, CFG, CROP_TOP_RATIO, CROP_BOTTOM_RATIO


# =========================
# Lane Tracker with Temporal Smoothing
# =========================
class LaneTracker:
    """Kalman filter ve exponential smoothing ile lane detection'ı stabilize et"""
    
    def __init__(self, alpha=0.7, max_history=5):
        """
        alpha: 0-1, smoothing factor (yüksek = daha stabil ama daha geç tepki)
        max_history: kaç frame'i tutacak
        """
        self.alpha = alpha
        self.max_history = max_history
        
        self.left_history = deque(maxlen=max_history)
        self.right_history = deque(maxlen=max_history)
        
        self.prev_left = None
        self.prev_right = None
    
    def smooth_lane(self, new_lane, prev_lane):
        """Exponential moving average"""
        if prev_lane is None:
            return new_lane
        if new_lane is None:
            return prev_lane
        
        # Interpolate between old and new
        smoothed = tuple(
            int(self.alpha * new + (1 - self.alpha) * old)
            for new, old in zip(new_lane, prev_lane)
        )
        return smoothed
    
    def update(self, left, right):
        """Lane'leri smooth et ve tracker'ı güncelle"""
        
        # History'ye ekle (None olanları da ekle)
        if left is not None:
            self.left_history.append(left)
        if right is not None:
            self.right_history.append(right)
        
        # Exponential smoothing
        left_smooth = self.smooth_lane(left, self.prev_left)
        right_smooth = self.smooth_lane(right, self.prev_right)
        
        self.prev_left = left_smooth
        self.prev_right = right_smooth
        
        return left_smooth, right_smooth
    
    def reset(self):
        """Tracker'ı sıfırla (hızlı yön değişimi için)"""
        self.left_history.clear()
        self.right_history.clear()
        self.prev_left = None
        self.prev_right = None


# =========================
# FPS Counter
# =========================
class FPSCounter:
    """Video işleme hızını ölç"""
    
    def __init__(self, window_size=30):
        self.window_size = window_size
        self.times = deque(maxlen=window_size)
    
    def tick(self):
        self.times.append(time.time())
    
    def get_fps(self):
        if len(self.times) < 2:
            return 0
        
        elapsed = self.times[-1] - self.times[0]
        if elapsed == 0:
            return 0
        
        return len(self.times) / elapsed
    
    def get_text(self):
        fps = self.get_fps()
        return f"FPS: {fps:.1f}"
    

# =========================
# Lane Pipeline for Videos
# =========================
def lane_pipeline_for_video(frame_bgr, cfg=CFG):
    """
    Video için: pipeline.lane_pipeline croplu sonuç döndürür.
    Biz croplu sonucu alıp orijinal (tam) frame içine geri yapıştırırız.
    Böylece VideoWriter her karede sabit boyut alır.
    """
    h, w = frame_bgr.shape[:2]
    top = int(h * CROP_TOP_RATIO)
    bottom = int(h * CROP_BOTTOM_RATIO)

    # Croplu pipeline'ı çalıştır
    cropped_result, steps, lanes = lane_pipeline(frame_bgr, cfg)

    # Tam kare oluştur ve croplu sonucu yerine koy
    full_frame = frame_bgr.copy()
    full_frame[top:bottom, :] = cropped_result

    return full_frame, steps, lanes


# =========================
# Main Video Processor
# =========================
def process_video(
    input_path,
    output_path,
    enable_smoothing=True,
    smoothing_alpha=0.7,
    show_debug=False,
    scale_factor=1.0
):
    """
    Video'yu işle ve lane detection sonuçlarını kaydet
    
    Args:
        input_path: Video dosya yolu
        output_path: Çıkış video yolu
        enable_smoothing: Temporal smoothing aktif et
        smoothing_alpha: Smoothing strength (0.5-0.95)
        show_debug: Debug bilgisi göster (FPS, status, vs.)
        scale_factor: Video ölçeğini değiştir (0.5 = yarı boyut)
    """
    
    # Video'yu aç
    cap = cv2.VideoCapture(str(input_path))
    
    if not cap.isOpened():
        print(f"Error: Could not open video: {input_path}")
        return False
    
    # Video özelliklerini al
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Ölçekleme hedef boyutu (input üzerinde)
    if scale_factor != 1.0:
        w = int(w * scale_factor)
        h = int(h * scale_factor)
    
    # Dinamik writer: İlk işlenen kareye göre açılacak
    out = None
    writer_size = None  # (w_out, h_out)
    
    # Tracker'ları başlat
    tracker = LaneTracker(alpha=smoothing_alpha) if enable_smoothing else None
    fps_counter = FPSCounter()
    
    # İstatistikler
    stats = {
        "total_frames": 0,
        "both_lanes": 0,
        "partial_lanes": 0,
        "no_lanes": 0,
    }
    
    print(f"\\n{'='*70}")
    print(f"Processing Video: {Path(input_path).name}")
    print(f"{'='*70}")
    print(f"Input Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}  -> Scale: {scale_factor}  -> Proc: {w}x{h}")
    print(f"FPS: {fps:.1f}")
    print(f"Total Frames (reported): {frame_count}")
    print(f"Smoothing: {'Enabled' if enable_smoothing else 'Disabled'}")
    print(f"{'='*70}\\n")
    
    frame_num = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_num += 1
            fps_counter.tick()
            
            # Ölçeklendir (pipeline öncesi)
            if scale_factor != 1.0:
                frame = cv2.resize(frame, (w, h))
            
            # Pipeline'ı çalıştır
            result, steps, lanes = lane_pipeline_for_video(frame, CFG)
            
            # Lane'leri smooth et
            if tracker is not None:
                left_smooth, right_smooth = tracker.update(lanes[0], lanes[1])
            else:
                left_smooth, right_smooth = lanes[0], lanes[1]
            
            # İstatistikleri güncelle
            if left_smooth and right_smooth:
                stats["both_lanes"] += 1
            elif left_smooth or right_smooth:
                stats["partial_lanes"] += 1
            else:
                stats["no_lanes"] += 1
            stats["total_frames"] += 1
            
            # ---------- DİNAMİK WRITER AÇILIŞI ----------
            if out is None:
                h_out, w_out = result.shape[:2]
                
                # Bazı codec'ler çift piksel ister -> garantile
                if w_out % 2: 
                    w_out -= 1
                if h_out % 2: 
                    h_out -= 1
                if (w_out, h_out) != (result.shape[1], result.shape[0]):
                    result = cv2.resize(result, (w_out, h_out))
                
                # Kapsayıcıya göre codec seç
                ext = Path(output_path).suffix.lower()
                if ext == '.avi':
                    fourcc = cv2.VideoWriter_fourcc(*'MJPG')   # en uyumlu
                elif ext == '.mp4':
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')   # çoğu build'de var
                else:
                    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
                
                out = cv2.VideoWriter(str(output_path), fourcc, fps, (w_out, h_out))
                if not out.isOpened():
                    print(f"Error: Could not create video writer: {output_path}")
                    cap.release()
                    return False
                writer_size = (w_out, h_out)
            # -------------------------------------------
            
            # Debug overlay’ler
            if show_debug:
                # FPS
                fps_text = fps_counter.get_text()
                cv2.putText(
                    result, fps_text,
                    (result.shape[1] - 180, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                # Frame numarası
                frame_text = f"Frame: {frame_num}/{frame_count or '?'}"
                cv2.putText(
                    result, frame_text,
                    (10, result.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )
                # Smoothing status
                smooth_text = f"Smoothing: {'ON' if tracker else 'OFF'}"
                cv2.putText(
                    result, smooth_text,
                    (10, result.shape[0] - 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (100, 200, 255),
                    2
                )
            
            # Yazmadan önce writer boyutuyla eşitle
            if (result.shape[1], result.shape[0]) != writer_size:
                result = cv2.resize(result, writer_size)
            
            out.write(np.ascontiguousarray(result))
            
            # Konsola progress (frame_count 0 gelebilir -> koruma)
            if frame_count and frame_num % max(1, frame_count // 20) == 0:
                progress = (frame_num / frame_count) * 100
                print(f"Progress: {progress:.1f}% ({frame_num}/{frame_count})")
    
    except KeyboardInterrupt:
        print("\\n Interrupted by user!")
        stats["total_frames"] = frame_num
    
    except Exception as e:
        print(f"\\n Error during processing: {e}")
        traceback.print_exc()
    
    finally:
        cap.release()
        if out is not None:
            out.release()
    
    # Sonuç özeti
    print(f"\\n{'='*70}")
    print(f"✓ Video processing complete!")
    print(f"{'='*70}")
    print(f"Output: {output_path}")
    print(f"Statistics:")
    print(f"   Total Frames: {stats['total_frames']}")
    print(f"   Both Lanes:   {stats['both_lanes']} "
          f"({stats['both_lanes']/max(1, stats['total_frames'])*100:.1f}%)")
    print(f"   Partial:      {stats['partial_lanes']} "
          f"({stats['partial_lanes']/max(1, stats['total_frames'])*100:.1f}%)")
    print(f"   No Lanes:     {stats['no_lanes']} "
          f"({stats['no_lanes']/max(1, stats['total_frames'])*100:.1f}%)")
    print(f"{'='*70}\\n")
    
    return True


# =========================
# Batch Processing
# =========================
def process_videos_batch(input_dir, output_dir, **kwargs):
    """Klasördeki tüm video'ları işle"""
    
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
    video_files = [
        f for f in input_dir.iterdir()
        if f.suffix.lower() in video_extensions
    ]
    
    if not video_files:
        print(f"No video files found in {input_dir}")
        return
    
    print(f"\\n Found {len(video_files)} video(s) to process\\n")
    
    for i, video_path in enumerate(video_files, 1):
        # Kapsayıcıya göre uygun codec kullanılabilsin diye uzantıyı koru
        out_name = f"processed_{video_path.stem}{video_path.suffix.lower()}"
        output_path = output_dir / out_name
        
        print(f"\\n[{i}/{len(video_files)}] Processing: {video_path.name}")
        success = process_video(video_path, output_path, **kwargs)
        
        if not success:
            print(f"Failed to process {video_path.name}")


# =========================
# Main Entry Point
# =========================
if __name__ == "__main__":
    # Tek video işle
    input_video = Path("data/videos_raw/video_0.mp4")
    # Uzantıya göre codec otomatik seçilecek
    output_video = Path("outputs/videos_processed/output_video_0.mp4")
    
    # Çıkış klasörü oluştur
    output_video.parent.mkdir(parents=True, exist_ok=True)
    
    # Video'yu işle
    if input_video.exists():
        process_video(
            input_path=input_video,
            output_path=output_video,
            enable_smoothing=True,
            smoothing_alpha=0.75,      # 0.5-0.95 arasında dene
            show_debug=True,           # FPS ve frame numarası göster
            scale_factor=1.0           # 0.5 = yarı boyut, hızlı işleme için
        )
    else:
        print(f"Input video not found: {input_video}")
    
    # Alternatif: Klasördeki tüm video'ları işle
    # process_videos_batch(
    #     input_dir="data/videos_raw",
    #     output_dir="data/videos_processed",
    #     enable_smoothing=True,
    #     smoothing_alpha=0.75,
    #     show_debug=True,
    #     scale_factor=1.0
    # )