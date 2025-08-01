"""
실시간 녹음 및 오디오 파일 처리 모듈
"""

import pyaudio
import wave
import numpy as np
import threading
import time
from typing import Optional, Callable, List
import os
from utils.audio_utils import validate_audio_file, load_audio, normalize_audio

class AudioRecorder:
    """실시간 오디오 녹음을 위한 클래스"""
    
    def __init__(self, 
                 sample_rate: int = 22050,
                 channels: int = 1,
                 chunk_size: int = 1024,
                 audio_format: int = pyaudio.paInt16):
        """
        Args:
            sample_rate (int): 샘플링 레이트
            channels (int): 채널 수 (1=모노, 2=스테레오)
            chunk_size (int): 오디오 청크 크기
            audio_format (int): 오디오 포맷
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.audio_format = audio_format
        
        self.audio = None
        self.stream = None
        self.frames = []
        self.is_recording = False
        self.recording_thread = None
        
        # 콜백 함수들
        self.on_recording_start: Optional[Callable] = None
        self.on_recording_stop: Optional[Callable] = None
        self.on_data_received: Optional[Callable[[np.ndarray], None]] = None
    
    def initialize_audio(self) -> bool:
        """오디오 시스템 초기화"""
        try:
            self.audio = pyaudio.PyAudio()
            return True
        except Exception as e:
            print(f"오디오 초기화 실패: {e}")
            return False
    
    def get_audio_devices(self) -> List[dict]:
        """사용 가능한 오디오 장치 목록 반환"""
        if not self.audio:
            self.initialize_audio()
        
        devices = []
        if self.audio:
            for i in range(self.audio.get_device_count()):
                device_info = self.audio.get_device_info_by_index(i)
                if device_info['maxInputChannels'] > 0:  # 입력 장치만
                    devices.append({
                        'index': i,
                        'name': device_info['name'],
                        'channels': device_info['maxInputChannels'],
                        'sample_rate': int(device_info['defaultSampleRate'])
                    })
        return devices
    
    def start_recording(self, device_index: Optional[int] = None) -> bool:
        """녹음 시작"""
        if self.is_recording:
            print("이미 녹음 중입니다.")
            return False
        
        try:
            if not self.audio:
                if not self.initialize_audio():
                    return False
            
            # 스트림 생성
            self.stream = self.audio.open(
                format=self.audio_format,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=self.chunk_size
            )
            
            self.frames = []
            self.is_recording = True
            
            # 녹음 스레드 시작
            self.recording_thread = threading.Thread(target=self._recording_worker)
            self.recording_thread.daemon = True
            self.recording_thread.start()
            
            if self.on_recording_start:
                self.on_recording_start()
            
            print("녹음이 시작되었습니다.")
            return True
            
        except Exception as e:
            print(f"녹음 시작 실패: {e}")
            self.is_recording = False
            return False
    
    def stop_recording(self) -> Optional[np.ndarray]:
        """녹음 중지 및 데이터 반환"""
        if not self.is_recording:
            print("녹음 중이 아닙니다.")
            return None
        
        self.is_recording = False
        
        # 녹음 스레드 종료 대기
        if self.recording_thread and self.recording_thread.is_alive():
            self.recording_thread.join(timeout=2.0)
        
        # 스트림 정리
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        
        if self.on_recording_stop:
            self.on_recording_stop()
        
        print("녹음이 중지되었습니다.")
        
        # 오디오 데이터 변환
        if self.frames:
            audio_data = self._frames_to_numpy()
            return audio_data
        
        return None
    
    def _recording_worker(self):
        """녹음 작업 스레드"""
        while self.is_recording and self.stream:
            try:
                data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                self.frames.append(data)
                
                # 실시간 데이터 콜백
                if self.on_data_received:
                    audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                    self.on_data_received(audio_chunk)
                    
            except Exception as e:
                print(f"녹음 중 오류: {e}")
                break
    
    def _frames_to_numpy(self) -> np.ndarray:
        """프레임 데이터를 numpy 배열로 변환"""
        if not self.frames:
            return np.array([])
        
        # 바이트 데이터를 numpy 배열로 변환
        audio_data = b''.join(self.frames)
        audio_array = np.frombuffer(audio_data, dtype=np.int16)
        
        # float32로 정규화 (-1.0 ~ 1.0)
        normalized_audio = audio_array.astype(np.float32) / 32768.0
        
        return normalized_audio
    
    def save_recording(self, filename: str, audio_data: Optional[np.ndarray] = None) -> bool:
        """녹음 데이터를 파일로 저장"""
        try:
            if audio_data is None:
                if not self.frames:
                    print("저장할 녹음 데이터가 없습니다.")
                    return False
                audio_data = self._frames_to_numpy()
            
            # WAV 파일로 저장
            audio_int16 = (audio_data * 32767).astype(np.int16)
            
            with wave.open(filename, 'wb') as wave_file:
                wave_file.setnchannels(self.channels)
                wave_file.setsampwidth(self.audio.get_sample_size(self.audio_format))
                wave_file.setframerate(self.sample_rate)
                wave_file.writeframes(audio_int16.tobytes())
            
            print(f"녹음이 저장되었습니다: {filename}")
            return True
            
        except Exception as e:
            print(f"녹음 저장 실패: {e}")
            return False
    
    def cleanup(self):
        """리소스 정리"""
        if self.is_recording:
            self.stop_recording()
        
        if self.audio:
            self.audio.terminate()
            self.audio = None

class AudioFileHandler:
    """오디오 파일 처리를 위한 클래스"""
    
    def __init__(self, target_sample_rate: int = 22050):
        """
        Args:
            target_sample_rate (int): 목표 샘플링 레이트
        """
        self.target_sample_rate = target_sample_rate
        self.supported_formats = ['.wav', '.mp3', '.flac', '.m4a', '.ogg', '.aac']
    
    def load_audio_file(self, file_path: str) -> Optional[np.ndarray]:
        """오디오 파일 로드"""
        try:
            # 파일 유효성 검사
            if not validate_audio_file(file_path):
                print(f"지원하지 않는 파일이거나 손상된 파일입니다: {file_path}")
                return None
            
            # 오디오 로드
            audio_data, sr = load_audio(file_path, sr=self.target_sample_rate)
            
            # 정규화
            normalized_audio = normalize_audio(audio_data)
            
            print(f"오디오 파일 로드 완료: {file_path}")
            print(f"길이: {len(normalized_audio) / self.target_sample_rate:.2f}초")
            
            return normalized_audio
            
        except Exception as e:
            print(f"오디오 파일 로드 실패: {e}")
            return None
    
    def get_file_info(self, file_path: str) -> Optional[dict]:
        """파일 정보 반환"""
        try:
            if not os.path.exists(file_path):
                return None
            
            audio_data, sr = load_audio(file_path, sr=None)  # 원본 샘플레이트 유지
            
            duration = len(audio_data) / sr
            file_size = os.path.getsize(file_path)
            
            return {
                'filename': os.path.basename(file_path),
                'duration': round(duration, 2),
                'sample_rate': sr,
                'channels': 1 if audio_data.ndim == 1 else audio_data.shape[0],
                'file_size': file_size,
                'format': os.path.splitext(file_path)[1].lower()
            }
            
        except Exception as e:
            print(f"파일 정보 조회 실패: {e}")
            return None
    
    def is_supported_format(self, file_path: str) -> bool:
        """지원하는 파일 형식인지 확인"""
        file_extension = os.path.splitext(file_path)[1].lower()
        return file_extension in self.supported_formats
    
    def batch_process_files(self, file_paths: List[str]) -> List[dict]:
        """여러 파일을 일괄 처리"""
        results = []
        
        for file_path in file_paths:
            try:
                if not self.is_supported_format(file_path):
                    results.append({
                        'file_path': file_path,
                        'success': False,
                        'error': '지원하지 않는 파일 형식'
                    })
                    continue
                
                audio_data = self.load_audio_file(file_path)
                file_info = self.get_file_info(file_path)
                
                if audio_data is not None:
                    results.append({
                        'file_path': file_path,
                        'success': True,
                        'audio_data': audio_data,
                        'file_info': file_info
                    })
                else:
                    results.append({
                        'file_path': file_path,
                        'success': False,
                        'error': '파일 로드 실패'
                    })
                    
            except Exception as e:
                results.append({
                    'file_path': file_path,
                    'success': False,
                    'error': str(e)
                })
        
        return results

# 전역 레코더 인스턴스
_global_recorder: Optional[AudioRecorder] = None

def get_recorder() -> AudioRecorder:
    """전역 레코더 인스턴스 반환"""
    global _global_recorder
    if _global_recorder is None:
        _global_recorder = AudioRecorder()
    return _global_recorder

def cleanup_recorder():
    """전역 레코더 정리"""
    global _global_recorder
    if _global_recorder:
        _global_recorder.cleanup()
        _global_recorder = None 