import time
import numpy as np
import cv2
from pathlib import Path
from ultralytics import YOLO
import onnxruntime as ort

def benchmark():
    # 1. Подгружаем DLL для Windows, чтобы ONNX увидел CUDA
    ort.preload_dlls()

    pt_model_path = "runs/detect/runs/ppe/e1_baseline-2/weights/best.pt"
    onnx_model_path = "runs/detect/runs/ppe/e1_baseline-2/weights/best.onnx"
    
    # Загружаем PyTorch
    pt_model = YOLO(pt_model_path)
    
    # Загружаем ONNX Runtime
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    ort_session = ort.InferenceSession(onnx_model_path, providers=providers)
    
    # Проверяем, на чем реально работает ONNX
    print(f"ONNX работает на: {ort_session.get_providers()[0]}")
    
    # Берем 1 тестовую картинку
    img_path = next(Path("data/test/images").glob("*.jpg"))
    img = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (640, 640))
    
    # --- PyTorch (GPU) ---
    print("Разогрев PyTorch...")
    for _ in range(5): pt_model.predict(img, imgsz=640, verbose=False)
    
    pt_times = []
    for _ in range(50):
        start = time.perf_counter()
        pt_model.predict(img, imgsz=640, verbose=False)
        pt_times.append((time.perf_counter() - start) * 1000)
    
    pt_median = np.median(pt_times)
    
    # --- ONNX Runtime ---
    print("Разогрев ONNX...")
    input_name = ort_session.get_inputs()[0].name
    blob = img_resized.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))
    blob = np.expand_dims(blob, axis=0)
    
    for _ in range(5): ort_session.run(None, {input_name: blob})
    
    onnx_times = []
    for _ in range(50):
        start = time.perf_counter()
        ort_session.run(None, {input_name: blob})
        onnx_times.append((time.perf_counter() - start) * 1000)
        
    onnx_median = np.median(onnx_times)
    
    print(f"\n=== Сравнение скорости (чистый инференс) ===")
    print(f"PyTorch (GPU): {pt_median:.2f} мс")
    print(f"ONNX:          {onnx_median:.2f} мс")
    print(f"Ускорение ONNX: {pt_median / onnx_median:.2f}x")
    
    # --- Сравнение количества детекций (через YOLO API) ---
    print("\n=== Проверка качества ===")
    onnx_yolo_model = YOLO(onnx_model_path)
    
    pt_res = pt_model.predict(img, imgsz=640, conf=0.25, verbose=False)[0]
    onnx_res = onnx_yolo_model.predict(img, imgsz=640, conf=0.25, verbose=False)[0]
    
    print(f"PyTorch нашел объектов: {len(pt_res.boxes)}")
    print(f"ONNX нашел объектов:    {len(onnx_res.boxes)}")

if __name__ == "__main__":
    benchmark()
