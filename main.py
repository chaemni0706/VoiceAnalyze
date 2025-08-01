"""
VoiceAnalyze - 음성 프로파일링 프로그램
메인 애플리케이션 파일
"""

import sys
import os
import tkinter as tk
from tkinter import messagebox
import traceback

# 현재 디렉토리를 Python 경로에 추가
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def check_dependencies():
    """필요한 패키지들이 설치되어 있는지 확인"""
    required_packages = [
        ('numpy', 'numpy'),
        ('librosa', 'librosa'),
        ('parselmouth', 'parselmouth'),
        ('scipy', 'scipy'),
        ('matplotlib', 'matplotlib'),
        ('reportlab', 'reportlab'),
        ('pyaudio', 'pyaudio')
    ]
    
    missing_packages = []
    
    for package_name, import_name in required_packages:
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(package_name)
    
    return missing_packages

def show_dependency_error(missing_packages):
    """의존성 오류 메시지 표시"""
    root = tk.Tk()
    root.withdraw()  # 메인 창 숨기기
    
    error_msg = f"""필요한 패키지들이 설치되지 않았습니다:

{', '.join(missing_packages)}

다음 명령어로 패키지를 설치해주세요:
pip install {' '.join(missing_packages)}

또는 requirements.txt를 사용하여:
pip install -r requirements.txt"""
    
    messagebox.showerror("패키지 설치 필요", error_msg)
    root.destroy()

def main():
    """메인 함수"""
    try:
        print("VoiceAnalyze - 음성 프로파일링 프로그램")
        print("=" * 50)
        
        # 의존성 확인
        print("패키지 의존성 확인 중...")
        missing_packages = check_dependencies()
        
        if missing_packages:
            print(f"❌ 누락된 패키지: {', '.join(missing_packages)}")
            show_dependency_error(missing_packages)
            return
        
        print("✅ 모든 패키지가 설치되어 있습니다.")
        
        # GUI 실행
        print("GUI 인터페이스를 시작합니다...")
        
        from gui import VoiceAnalyzeGUI
        
        app = VoiceAnalyzeGUI()
        app.run()
        
    except ImportError as e:
        error_msg = f"모듈 임포트 오류: {e}\n\n필요한 패키지들이 설치되어 있는지 확인해주세요."
        print(f"❌ {error_msg}")
        
        # GUI로도 오류 표시
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("모듈 오류", error_msg)
            root.destroy()
        except:
            pass
    
    except Exception as e:
        error_msg = f"프로그램 실행 중 오류가 발생했습니다:\n\n{str(e)}"
        print(f"❌ {error_msg}")
        print("\n상세 오류 정보:")
        traceback.print_exc()
        
        # GUI로도 오류 표시
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("실행 오류", error_msg)
            root.destroy()
        except:
            pass

if __name__ == "__main__":
    main() 