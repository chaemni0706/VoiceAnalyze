"""
음성 분석 프로그램 GUI 인터페이스
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import os
import time
from typing import Optional, Dict
import numpy as np

from voice_analyzer import VoiceAnalyzer
from audio_recorder import AudioRecorder, AudioFileHandler, get_recorder, cleanup_recorder
from report_generator import VoiceReportGenerator
from utils.audio_utils import normalize_audio, remove_silence

class VoiceAnalyzeGUI:
    """음성 분석 프로그램 GUI 메인 클래스"""
    
    def __init__(self):
        """GUI 초기화"""
        self.root = tk.Tk()
        self.root.title("VoiceAnalyze - 음성 프로파일링 프로그램")
        self.root.geometry("800x700")
        
        # 컴포넌트 초기화
        self.voice_analyzer = VoiceAnalyzer()
        self.audio_handler = AudioFileHandler()
        self.report_generator = VoiceReportGenerator()
        self.recorder = get_recorder()
        
        # 상태 변수들
        self.current_audio_data: Optional[np.ndarray] = None
        self.analysis_results: Optional[Dict] = None
        self.is_recording = False
        self.recording_duration = 0
        
        # GUI 구성
        self.setup_gui()
        self.setup_recording_callbacks()
    
    def setup_gui(self):
        """GUI 구성 요소들 설정"""
        # 메인 프레임
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 제목
        title_label = ttk.Label(main_frame, text="🎤 VoiceAnalyze", 
                               font=("Arial", 20, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # 입력 섹션
        self.setup_input_section(main_frame)
        
        # 분석 결과 섹션
        self.setup_analysis_section(main_frame)
        
        # 버튼 섹션
        self.setup_button_section(main_frame)
        
        # 상태 바
        self.setup_status_bar(main_frame)
        
        # 창 크기 조절 설정
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
    
    def setup_input_section(self, parent):
        """입력 섹션 설정"""
        # 입력 방식 선택 프레임
        input_frame = ttk.LabelFrame(parent, text="📁 오디오 입력", padding="10")
        input_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # 파일 업로드 섹션
        file_frame = ttk.Frame(input_frame)
        file_frame.grid(row=0, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Label(file_frame, text="파일 업로드:").grid(row=0, column=0, sticky=tk.W)
        
        self.file_path_var = tk.StringVar()
        self.file_entry = ttk.Entry(file_frame, textvariable=self.file_path_var, width=50)
        self.file_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(10, 5))
        
        self.browse_button = ttk.Button(file_frame, text="찾아보기", 
                                       command=self.browse_file)
        self.browse_button.grid(row=0, column=2, padx=(5, 0))
        
        file_frame.columnconfigure(1, weight=1)
        
        # 구분선
        ttk.Separator(input_frame, orient='horizontal').grid(
            row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=10)
        
        # 실시간 녹음 섹션
        record_frame = ttk.Frame(input_frame)
        record_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E))
        
        ttk.Label(record_frame, text="실시간 녹음:").grid(row=0, column=0, sticky=tk.W)
        
        self.record_button = ttk.Button(record_frame, text="🎙️ 녹음 시작", 
                                       command=self.toggle_recording)
        self.record_button.grid(row=0, column=1, padx=(10, 5))
        
        # 녹음 시간 표시
        self.record_time_var = tk.StringVar(value="00:00")
        self.record_time_label = ttk.Label(record_frame, textvariable=self.record_time_var,
                                          font=("Arial", 12, "bold"))
        self.record_time_label.grid(row=0, column=2, padx=(10, 0))
        
        # 오디오 장치 선택
        device_frame = ttk.Frame(input_frame)
        device_frame.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(10, 0))
        
        ttk.Label(device_frame, text="오디오 장치:").grid(row=0, column=0, sticky=tk.W)
        
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(device_frame, textvariable=self.device_var, 
                                        state="readonly", width=40)
        self.device_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(10, 0))
        
        self.refresh_devices()
        
        device_frame.columnconfigure(1, weight=1)
        input_frame.columnconfigure(1, weight=1)
    
    def setup_analysis_section(self, parent):
        """분석 결과 섹션 설정"""
        analysis_frame = ttk.LabelFrame(parent, text="📊 분석 결과", padding="10")
        analysis_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), 
                           pady=(0, 10))
        
        # 분석 버튼
        self.analyze_button = ttk.Button(analysis_frame, text="🔍 음성 분석 시작", 
                                        command=self.start_analysis, state="disabled")
        self.analyze_button.grid(row=0, column=0, pady=(0, 10))
        
        # 진행률 표시
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(analysis_frame, variable=self.progress_var,
                                           maximum=100, length=300)
        self.progress_bar.grid(row=0, column=1, padx=(10, 0), pady=(0, 10))
        
        # 결과 표시 영역
        self.result_text = scrolledtext.ScrolledText(analysis_frame, height=15, width=70,
                                                    wrap=tk.WORD, font=("Consolas", 10))
        self.result_text.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        analysis_frame.columnconfigure(1, weight=1)
        analysis_frame.rowconfigure(1, weight=1)
    
    def setup_button_section(self, parent):
        """버튼 섹션 설정"""
        button_frame = ttk.Frame(parent)
        button_frame.grid(row=3, column=0, columnspan=3, pady=(0, 10))
        
        # 보고서 생성 버튼
        self.report_button = ttk.Button(button_frame, text="📄 PDF 보고서 생성", 
                                       command=self.generate_report, state="disabled")
        self.report_button.grid(row=0, column=0, padx=(0, 10))
        
        # 요약 보고서 버튼
        self.summary_button = ttk.Button(button_frame, text="📝 요약 보고서 생성", 
                                        command=self.generate_summary, state="disabled")
        self.summary_button.grid(row=0, column=1, padx=(0, 10))
        
        # 결과 저장 버튼
        self.save_button = ttk.Button(button_frame, text="💾 결과 저장", 
                                     command=self.save_results, state="disabled")
        self.save_button.grid(row=0, column=2, padx=(0, 10))
        
        # 초기화 버튼
        self.clear_button = ttk.Button(button_frame, text="🔄 초기화", 
                                      command=self.clear_all)
        self.clear_button.grid(row=0, column=3)
    
    def setup_status_bar(self, parent):
        """상태 바 설정"""
        self.status_var = tk.StringVar(value="준비됨")
        status_bar = ttk.Label(parent, textvariable=self.status_var, 
                              relief=tk.SUNKEN, anchor=tk.W)
        status_bar.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E))
    
    def setup_recording_callbacks(self):
        """녹음 콜백 함수들 설정"""
        self.recorder.on_recording_start = self.on_recording_start
        self.recorder.on_recording_stop = self.on_recording_stop
    
    def refresh_devices(self):
        """오디오 장치 목록 새로고침"""
        try:
            devices = self.recorder.get_audio_devices()
            device_names = [f"{d['index']}: {d['name']}" for d in devices]
            
            self.device_combo['values'] = device_names
            if device_names:
                self.device_combo.current(0)
                
        except Exception as e:
            messagebox.showerror("오류", f"오디오 장치 조회 실패: {e}")
    
    def browse_file(self):
        """파일 선택 대화상자"""
        file_types = [
            ("오디오 파일", "*.wav *.mp3 *.flac *.m4a *.ogg *.aac"),
            ("WAV 파일", "*.wav"),
            ("MP3 파일", "*.mp3"),
            ("모든 파일", "*.*")
        ]
        
        filename = filedialog.askopenfilename(
            title="오디오 파일 선택",
            filetypes=file_types
        )
        
        if filename:
            self.file_path_var.set(filename)
            self.load_audio_file(filename)
    
    def load_audio_file(self, file_path: str):
        """오디오 파일 로드"""
        try:
            self.update_status("파일 로드 중...")
            
            # 파일 정보 확인
            file_info = self.audio_handler.get_file_info(file_path)
            if not file_info:
                messagebox.showerror("오류", "파일 정보를 읽을 수 없습니다.")
                return
            
            # 오디오 데이터 로드
            audio_data = self.audio_handler.load_audio_file(file_path)
            if audio_data is None:
                messagebox.showerror("오류", "오디오 파일을 로드할 수 없습니다.")
                return
            
            self.current_audio_data = audio_data
            
            # 파일 정보 표시
            info_text = f"""파일 정보:
• 파일명: {file_info['filename']}
• 길이: {file_info['duration']}초
• 샘플레이트: {file_info['sample_rate']} Hz
• 파일 크기: {file_info['file_size'] / 1024:.1f} KB

✅ 파일이 성공적으로 로드되었습니다.
"""
            
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, info_text)
            
            self.analyze_button.config(state="normal")
            self.update_status("파일 로드 완료")
            
        except Exception as e:
            messagebox.showerror("오류", f"파일 로드 중 오류가 발생했습니다: {e}")
            self.update_status("파일 로드 실패")
    
    def toggle_recording(self):
        """녹음 시작/중지 토글"""
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()
    
    def start_recording(self):
        """녹음 시작"""
        try:
            # 선택된 장치 인덱스 확인
            device_index = None
            if self.device_var.get():
                device_index = int(self.device_var.get().split(':')[0])
            
            success = self.recorder.start_recording(device_index)
            if not success:
                messagebox.showerror("오류", "녹음을 시작할 수 없습니다.")
                return
            
            self.is_recording = True
            self.recording_duration = 0
            
            # UI 업데이트
            self.record_button.config(text="⏹️ 녹음 중지")
            self.browse_button.config(state="disabled")
            self.analyze_button.config(state="disabled")
            
            # 녹음 시간 업데이트 시작
            self.update_recording_time()
            
        except Exception as e:
            messagebox.showerror("오류", f"녹음 시작 실패: {e}")
    
    def stop_recording(self):
        """녹음 중지"""
        try:
            audio_data = self.recorder.stop_recording()
            
            if audio_data is not None and len(audio_data) > 0:
                # 무음 제거 및 정규화
                processed_audio = remove_silence(audio_data, self.recorder.sample_rate)
                self.current_audio_data = normalize_audio(processed_audio)
                
                # 결과 표시
                duration = len(self.current_audio_data) / self.recorder.sample_rate
                info_text = f"""녹음 완료:
• 녹음 시간: {duration:.2f}초
• 샘플레이트: {self.recorder.sample_rate} Hz
• 데이터 길이: {len(self.current_audio_data):,} 샘플

✅ 녹음이 성공적으로 완료되었습니다.
"""
                
                self.result_text.delete(1.0, tk.END)
                self.result_text.insert(tk.END, info_text)
                
                self.analyze_button.config(state="normal")
                self.update_status("녹음 완료")
            else:
                messagebox.showwarning("경고", "녹음된 데이터가 없습니다.")
                self.update_status("녹음 실패")
            
        except Exception as e:
            messagebox.showerror("오류", f"녹음 중지 실패: {e}")
            self.update_status("녹음 오류")
        
        finally:
            self.is_recording = False
            
            # UI 복원
            self.record_button.config(text="🎙️ 녹음 시작")
            self.browse_button.config(state="normal")
            self.record_time_var.set("00:00")
    
    def update_recording_time(self):
        """녹음 시간 업데이트"""
        if self.is_recording:
            self.recording_duration += 1
            minutes = self.recording_duration // 60
            seconds = self.recording_duration % 60
            self.record_time_var.set(f"{minutes:02d}:{seconds:02d}")
            
            # 1초 후 다시 호출
            self.root.after(1000, self.update_recording_time)
    
    def on_recording_start(self):
        """녹음 시작 콜백"""
        self.update_status("녹음 중...")
    
    def on_recording_stop(self):
        """녹음 중지 콜백"""
        self.update_status("녹음 처리 중...")
    
    def start_analysis(self):
        """음성 분석 시작"""
        if self.current_audio_data is None:
            messagebox.showwarning("경고", "분석할 오디오 데이터가 없습니다.")
            return
        
        # 분석을 별도 스레드에서 실행
        self.analyze_button.config(state="disabled")
        self.update_status("음성 분석 중...")
        
        analysis_thread = threading.Thread(target=self.perform_analysis)
        analysis_thread.daemon = True
        analysis_thread.start()
    
    def perform_analysis(self):
        """음성 분석 수행 (백그라운드)"""
        try:
            # 진행률 초기화
            self.root.after(0, lambda: self.progress_var.set(0))
            
            # 분석 수행
            self.root.after(0, lambda: self.progress_var.set(20))
            self.root.after(0, lambda: self.update_status("F0 분석 중..."))
            
            results = self.voice_analyzer.analyze_voice(self.current_audio_data)
            
            self.root.after(0, lambda: self.progress_var.set(100))
            
            # 결과 저장
            self.analysis_results = results
            
            # UI 업데이트는 메인 스레드에서
            self.root.after(0, self.display_analysis_results, self.analysis_results)
            self.root.after(0, lambda: self.analyze_button.config(state="normal"))
            self.root.after(0, lambda: self.update_status("분석 완료"))
            
        except Exception as e:
            error_msg = f"분석 중 오류 발생: {e}"
            self.root.after(0, lambda: messagebox.showerror("오류", error_msg))
            self.root.after(0, lambda: self.analyze_button.config(state="normal"))
            self.root.after(0, lambda: self.update_status("분석 실패"))
    
    def display_analysis_results(self, results: Dict):
        """분석 결과를 화면에 표시"""
        try:
            result_text = "🎯 음성 분석 결과\n" + "="*50 + "\n\n"
            
            # 전체 인상
            impression = results.get('overall_impression', {})
            primary_impression = impression.get('primary_impression', '분석된 음성 특성')
            result_text += f"💝 전체 인상\n   {primary_impression}\n\n"
            
            # F0 분석 - 새로운 구조에 맞게 수정
            f0_data = results.get('f0_analysis', {})
            result_text += "🎵 기본 주파수 (F0)\n"
            result_text += f"   평균: {f0_data.get('mean_f0', 0):.2f} Hz\n"
            result_text += f"   범위: {f0_data.get('min_f0', 0):.2f} ~ {f0_data.get('max_f0', 0):.2f} Hz\n"
            
            # 안정성 정보 개선
            stability = f0_data.get('stability_analysis', {})
            if isinstance(stability, dict):
                stability_grade = stability.get('grade', 'N/A')
                stability_desc = stability.get('description', 'N/A')
            else:
                stability_grade = str(stability) if stability else 'N/A'
                stability_desc = 'N/A'
            
            result_text += f"   안정성: {stability_grade}\n"
            if stability_desc != 'N/A':
                result_text += f"   특성: {stability_desc}\n"
            
            # 음성 타입 정보 개선
            voice_type = f0_data.get('voice_type', {})
            if isinstance(voice_type, dict):
                primary_type = voice_type.get('primary_type', '중음역')
                characteristics = voice_type.get('characteristics', [])
                result_text += f"   음성 타입: {primary_type}\n"
                if characteristics:
                    result_text += f"   특징: {', '.join(characteristics)}\n"
            else:
                result_text += f"   음성 타입: {voice_type}\n"
            result_text += "\n"
            
            # HNR 분석 - 개선
            hnr_data = results.get('hnr_analysis', {})
            result_text += "🔊 명료도 (HNR)\n"
            result_text += f"   평균: {hnr_data.get('mean_hnr', 0):.2f} dB\n"
            
            # 품질 등급 표시 개선
            voice_quality = hnr_data.get('voice_quality_detailed', {})
            if isinstance(voice_quality, dict):
                quality_grade = voice_quality.get('grade', '양호')
                quality_desc = voice_quality.get('description', '일반적인 음성 품질')
                result_text += f"   품질 등급: {quality_grade}\n"
                result_text += f"   설명: {quality_desc}\n"
            else:
                result_text += f"   품질: {hnr_data.get('voice_quality', 'N/A')}\n"
            
            # 전문가 평가 추가
            professional_assessment = hnr_data.get('professional_assessment', '')
            if professional_assessment:
                result_text += f"   전문가 평가: {professional_assessment}\n"
            result_text += "\n"
            
            # Formant 분석 - 개선
            formant_data = results.get('formant_analysis', {})
            result_text += "🗣️ 공명 특성 (Formant)\n"
            
            # F1, F2, F3 통계 정보
            f1_stats = formant_data.get('f1_statistics', {})
            f2_stats = formant_data.get('f2_statistics', {})
            f3_stats = formant_data.get('f3_statistics', {})
            
            if f1_stats and f1_stats.get('mean', 0) > 0:
                result_text += f"   F1 (제1공명): {f1_stats.get('mean', 0):.0f} Hz\n"
                result_text += f"   F2 (제2공명): {f2_stats.get('mean', 0):.0f} Hz\n"
                result_text += f"   F3 (제3공명): {f3_stats.get('mean', 0):.0f} Hz\n"
                
                # 조음 정확도
                articulation = formant_data.get('articulation_precision', {})
                if isinstance(articulation, dict):
                    precision = articulation.get('precision', '정확한 조음')
                    result_text += f"   조음 정확도: {precision}\n"
                
                # 명료도 지수
                clarity_index = formant_data.get('speech_clarity_index', 0)
                if clarity_index > 0:
                    result_text += f"   명료도 지수: {clarity_index}/100\n"
            else:
                result_text += f"   F1: {formant_data.get('mean_f1', 0):.2f} Hz\n"
                result_text += f"   F2: {formant_data.get('mean_f2', 0):.2f} Hz\n"
                result_text += f"   조음 품질: {formant_data.get('articulation_quality', 'N/A')}\n"
            result_text += "\n"
            
            # 억양 패턴 분석 - 개선
            prosody_data = results.get('prosody_analysis', {})
            result_text += "📈 억양 패턴\n"
            
            # 강도 통계
            intensity_stats = prosody_data.get('intensity_statistics', {})
            if intensity_stats:
                result_text += f"   평균 강도: {intensity_stats.get('mean', 0):.2f} dB\n"
                result_text += f"   강도 변화: {intensity_stats.get('range', 0):.2f} dB\n"
                
                # 억양 패턴 특성
                intonation = prosody_data.get('intonation_patterns', {})
                if isinstance(intonation, dict):
                    pattern = intonation.get('pattern', '자연스러운 억양')
                    result_text += f"   억양 패턴: {pattern}\n"
                
                # 표현력 평가
                expressiveness = prosody_data.get('emotional_expressiveness', {})
                if isinstance(expressiveness, dict):
                    level = expressiveness.get('level', '적절한 표현력')
                    result_text += f"   표현력: {level}\n"
            else:
                result_text += f"   패턴: {prosody_data.get('prosody_pattern', 'N/A')}\n"
                result_text += f"   강도 변화: {prosody_data.get('intensity_range', 0):.2f} dB\n"
            result_text += "\n"
            
            # 발화 캐릭터 분석 - 개선
            character_data = results.get('speech_characteristics', {})
            if not character_data:  # 이전 버전 호환성
                character_data = results.get('character_analysis', {})
            
            result_text += "🎭 발화 캐릭터\n"
            
            # 키워드들
            keywords = character_data.get('character_keywords', [])
            if keywords:
                result_text += f"   키워드: {', '.join(keywords)}\n"
            else:
                result_text += "   키워드: 자연스러운, 균형잡힌\n"
            
            # 말하기 스타일
            speaking_style = character_data.get('speaking_style', {})
            if isinstance(speaking_style, dict):
                style_type = speaking_style.get('primary_style', '균형잡힌 커뮤니케이션 스타일')
                result_text += f"   스타일: {style_type}\n"
                
                # 특성들
                characteristics = speaking_style.get('characteristics', [])
                if characteristics:
                    result_text += f"   특성: {', '.join(characteristics)}\n"
            else:
                result_text += f"   스타일: {speaking_style if speaking_style else 'N/A'}\n"
            
            # 에너지 안정성
            energy_stability = character_data.get('energy_stability', 0)
            if energy_stability > 0:
                result_text += f"   에너지 안정성: {energy_stability:.3f}\n"
            result_text += "\n"
            
            # 심리언어학적 특성 추가
            psychological_data = results.get('psychological_analysis', {})
            if psychological_data:
                result_text += "🧠 심리적 특성\n"
                
                # 성격적 특성
                traits = psychological_data.get('psychological_traits', [])
                if traits:
                    result_text += f"   성격 특성: {', '.join(traits)}\n"
                
                # 의사소통 스타일
                comm_style = psychological_data.get('communication_style', '')
                if comm_style:
                    result_text += f"   의사소통: {comm_style}\n"
                
                # 전문적 인상
                professional = psychological_data.get('professional_presence', '')
                if professional:
                    result_text += f"   전문적 인상: {professional}\n"
                result_text += "\n"
            
            # 발랄함 점수 표시 (새로 추가)
            if 'liveliness_score' in impression:
                liveliness = impression['liveliness_score']
                result_text += f"✨ 발랄함 지수: {liveliness}/100\n"
                if liveliness >= 70:
                    result_text += "   매우 발랄하고 생기 넘치는 음성!\n"
                elif liveliness >= 50:
                    result_text += "   활기차고 표현력 있는 음성!\n"
                else:
                    result_text += "   차분하고 안정적인 음성\n"
                result_text += "\n"
            
            result_text += "="*50 + "\n"
            result_text += "✅ 분석이 완료되었습니다.\n"
            
            # 결과 표시
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, result_text)
            
            print("분석 결과가 화면에 표시되었습니다.")
            
        except Exception as e:
            error_msg = f"결과 표시 중 오류 발생: {e}\n원본 결과:\n{results}"
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, error_msg)
            print(f"결과 표시 오류: {e}")
    
    def generate_report(self):
        """PDF 보고서 생성"""
        if not self.analysis_results:
            messagebox.showwarning("경고", "분석 결과가 없습니다.")
            return
        
        try:
            self.update_status("PDF 보고서 생성 중...")
            
            report_path = self.report_generator.generate_report(
                self.analysis_results,
                self.current_audio_data,
                self.voice_analyzer.sample_rate
            )
            
            if report_path:
                messagebox.showinfo("완료", f"PDF 보고서가 생성되었습니다:\n{report_path}")
                self.update_status("PDF 보고서 생성 완료")
            else:
                messagebox.showerror("오류", "PDF 보고서 생성에 실패했습니다.")
                self.update_status("PDF 보고서 생성 실패")
                
        except Exception as e:
            messagebox.showerror("오류", f"보고서 생성 중 오류: {e}")
            self.update_status("보고서 생성 오류")
    
    def generate_summary(self):
        """요약 보고서 생성"""
        if not self.analysis_results:
            messagebox.showwarning("경고", "분석 결과가 없습니다.")
            return
        
        try:
            self.update_status("요약 보고서 생성 중...")
            
            summary_path = self.report_generator.create_simple_summary_report(
                self.analysis_results
            )
            
            if summary_path:
                messagebox.showinfo("완료", f"요약 보고서가 생성되었습니다:\n{summary_path}")
                self.update_status("요약 보고서 생성 완료")
            else:
                messagebox.showerror("오류", "요약 보고서 생성에 실패했습니다.")
                self.update_status("요약 보고서 생성 실패")
                
        except Exception as e:
            messagebox.showerror("오류", f"요약 보고서 생성 중 오류: {e}")
            self.update_status("요약 보고서 생성 오류")
    
    def save_results(self):
        """분석 결과 저장"""
        if not self.analysis_results:
            messagebox.showwarning("경고", "저장할 결과가 없습니다.")
            return
        
        try:
            filename = filedialog.asksaveasfilename(
                title="분석 결과 저장",
                defaultextension=".txt",
                filetypes=[("텍스트 파일", "*.txt"), ("모든 파일", "*.*")]
            )
            
            if filename:
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(self.result_text.get(1.0, tk.END))
                
                messagebox.showinfo("완료", f"결과가 저장되었습니다:\n{filename}")
                self.update_status("결과 저장 완료")
                
        except Exception as e:
            messagebox.showerror("오류", f"결과 저장 중 오류: {e}")
            self.update_status("결과 저장 실패")
    
    def clear_all(self):
        """모든 데이터 초기화"""
        self.current_audio_data = None
        self.analysis_results = None
        
        self.file_path_var.set("")
        self.result_text.delete(1.0, tk.END)
        self.progress_var.set(0)
        
        # 버튼 상태 초기화
        self.analyze_button.config(state="disabled")
        self.report_button.config(state="disabled")
        self.summary_button.config(state="disabled")
        self.save_button.config(state="disabled")
        
        self.update_status("초기화 완료")
    
    def update_status(self, message: str):
        """상태 바 업데이트"""
        self.status_var.set(message)
    
    def on_closing(self):
        """프로그램 종료 처리"""
        try:
            # 녹음 중이면 중지
            if self.is_recording:
                self.recorder.stop_recording()
            
            # 리소스 정리
            cleanup_recorder()
            
        except Exception as e:
            print(f"종료 처리 중 오류: {e}")
        
        finally:
            self.root.destroy()
    
    def run(self):
        """GUI 실행"""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()

def main():
    """메인 함수"""
    try:
        app = VoiceAnalyzeGUI()
        app.run()
    except Exception as e:
        print(f"프로그램 실행 중 오류: {e}")
        messagebox.showerror("오류", f"프로그램 실행 중 오류가 발생했습니다:\n{e}")

if __name__ == "__main__":
    main() 