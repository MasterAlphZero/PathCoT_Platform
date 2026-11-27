import sys
import os

print("=" * 60)
print("Python 环境验证测试")
print("=" * 60)
print(f"编码: {sys.stdout.encoding}")

print(f"\n[1] Python 版本: {sys.version}")
print(f"[2] Python 可执行文件路径: {sys.executable}")
print(f"[3] 当前工作目录: {os.getcwd()}")
print(f"[4] Python 路径 (sys.path):")
for i, p in enumerate(sys.path, 1):
    print(f"    {i}. {p}")

print("\n[5] 检查关键依赖包:")
packages = ['torch', 'flask', 'numpy', 'PIL', 'cv2', 'openai', 'gradio']
for pkg in packages:
    try:
        if pkg == 'PIL':
            import PIL
            print(f"    [OK] PIL (Pillow): {PIL.__version__}")
        elif pkg == 'cv2':
            import cv2
            print(f"    [OK] cv2 (OpenCV): {cv2.__version__}")
        else:
            mod = __import__(pkg)
            version = getattr(mod, '__version__', 'installed')
            print(f"    [OK] {pkg}: {version}")
    except ImportError:
        print(f"    [MISSING] {pkg}: not installed")

print("\n[6] 检查 PyTorch CPU 版本:")
try:
    import torch
    print(f"    PyTorch 版本: {torch.__version__}")
    print(f"    CUDA 可用: {torch.cuda.is_available()}")
    print(f"    设备数量: {torch.cuda.device_count() if torch.cuda.is_available() else 0}")
except ImportError:
    print("    PyTorch 未安装")

print("\n" + "=" * 60)
print("环境验证完成!")
print("=" * 60)
