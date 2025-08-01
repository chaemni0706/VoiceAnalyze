"""
음성 처리를 위한 유틸리티 함수들
"""

import numpy as np
import librosa
import soundfile as sf
from typing import Tuple, Optional
import os

def load_audio(file_path: str, sr: int = 22050) -> Tuple[np.ndarray, int]:
    """
    오디오 파일을 로드합니다.
    
    Args:
        file_path (str): 오디오 파일 경로
        sr (int): 샘플링 레이트 (기본값: 22050)
    
    Returns:
        Tuple[np.ndarray, int]: (오디오 데이터, 샘플링 레이트)
    """
    try:
        audio_data, sampling_rate = librosa.load(file_path, sr=sr)
        return audio_data, sampling_rate
    except Exception as e:
        raise ValueError(f"오디오 파일 로드 실패: {e}")

def save_audio(audio_data: np.ndarray, file_path: str, sr: int = 22050) -> None:
    """
    오디오 데이터를 파일로 저장합니다.
    
    Args:
        audio_data (np.ndarray): 오디오 데이터
        file_path (str): 저장할 파일 경로
        sr (int): 샘플링 레이트
    """
    try:
        sf.write(file_path, audio_data, sr)
    except Exception as e:
        raise ValueError(f"오디오 파일 저장 실패: {e}")

def validate_audio_file(file_path: str) -> bool:
    """
    오디오 파일의 유효성을 검사합니다.
    
    Args:
        file_path (str): 오디오 파일 경로
    
    Returns:
        bool: 유효한 파일인지 여부
    """
    if not os.path.exists(file_path):
        return False
    
    try:
        # 지원하는 오디오 형식 확인
        supported_formats = ['.wav', '.mp3', '.flac', '.m4a', '.ogg']
        file_extension = os.path.splitext(file_path)[1].lower()
        
        if file_extension not in supported_formats:
            return False
        
        # 파일 로드 테스트
        librosa.load(file_path, duration=0.1)  # 0.1초만 로드해서 테스트
        return True
    except:
        return False

def normalize_audio(audio_data: np.ndarray) -> np.ndarray:
    """
    오디오 데이터를 정규화합니다.
    
    Args:
        audio_data (np.ndarray): 원본 오디오 데이터
        
    Returns:
        np.ndarray: 정규화된 오디오 데이터
    """
    # RMS 기반 정규화
    rms = np.sqrt(np.mean(audio_data**2))
    if rms > 0:
        normalized = audio_data / rms * 0.1  # -20dB 정도로 정규화
        # 클리핑 방지
        normalized = np.clip(normalized, -1.0, 1.0)
        return normalized
    else:
        return audio_data

def remove_silence(audio_data: np.ndarray, sr: int, 
                  top_db: int = 20) -> np.ndarray:
    """
    오디오에서 무음 구간을 제거합니다.
    
    Args:
        audio_data (np.ndarray): 오디오 데이터
        sr (int): 샘플링 레이트
        top_db (int): 무음 임계값 (dB)
        
    Returns:
        np.ndarray: 무음이 제거된 오디오 데이터
    """
    try:
        # 무음이 아닌 구간 찾기
        intervals = librosa.effects.split(audio_data, top_db=top_db)
        
        # 무음이 아닌 구간들을 연결
        if len(intervals) > 0:
            non_silent_audio = []
            for start, end in intervals:
                non_silent_audio.append(audio_data[start:end])
            
            if non_silent_audio:
                return np.concatenate(non_silent_audio)
        
        # 무음 제거가 실패하면 원본 반환
        return audio_data
    except:
        return audio_data

def get_audio_duration(file_path: str) -> float:
    """
    오디오 파일의 길이를 반환합니다.
    
    Args:
        file_path (str): 오디오 파일 경로
        
    Returns:
        float: 오디오 길이 (초)
    """
    try:
        duration = librosa.get_duration(path=file_path)
        return duration
    except Exception as e:
        raise ValueError(f"오디오 길이 계산 실패: {e}")

def create_spectrogram(audio_data: np.ndarray, sr: int, 
                      n_fft: int = 2048, hop_length: int = 512) -> np.ndarray:
    """
    오디오 데이터에서 스펙트로그램을 생성합니다.
    
    Args:
        audio_data (np.ndarray): 오디오 데이터
        sr (int): 샘플링 레이트
        n_fft (int): FFT 윈도우 크기
        hop_length (int): 홉 길이
        
    Returns:
        np.ndarray: 스펙트로그램 데이터
    """
    try:
        # 멜 스펙트로그램 생성
        mel_spec = librosa.feature.melspectrogram(
            y=audio_data,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=128
        )
        
        # dB 스케일로 변환
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    except Exception as e:
        raise ValueError(f"스펙트로그램 생성 실패: {e}") 