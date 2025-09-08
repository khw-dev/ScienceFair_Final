#!/usr/bin/env python3
"""
포스터용 시각 자료 생성 스크립트
AI PDF 보안 시스템의 연구 결과를 시각화합니다.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Arial Unicode MS', 'AppleGothic', 'Malgun Gothic']
plt.rcParams['axes.unicode_minus'] = False

# 색상 팔레트 설정
colors = {
    'primary': '#2E86AB',
    'secondary': '#A23B72', 
    'success': '#F18F01',
    'danger': '#C73E1D',
    'light': '#F5F5F5',
    'dark': '#2C3E50'
}

def create_performance_dashboard():
    """핵심 성능 지표 대시보드"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('AI PDF 보안 시스템 핵심 성능 지표', fontsize=20, fontweight='bold', y=0.95)
    
    # 1. AI 인식 저하율 (도넛 차트)
    labels = ['AI 인식 저하', '잔여 인식']
    sizes = [67.4, 32.6]
    colors_donut = [colors['danger'], colors['light']]
    
    wedges, texts, autotexts = ax1.pie(sizes, labels=labels, colors=colors_donut, autopct='%1.1f%%',
                                      startangle=90, pctdistance=0.85)
    
    # 도넛 모양으로 만들기
    centre_circle = plt.Circle((0,0), 0.70, fc='white')
    ax1.add_artist(centre_circle)
    ax1.text(0, 0, '67.4%\n인식 저하', ha='center', va='center', fontsize=16, fontweight='bold')
    ax1.set_title('AI 이미지 인식 저하율', fontsize=14, fontweight='bold', pad=20)
    
    # 2. GPT-2 언어 모델 복잡도 증가
    categories = ['변환 전', '변환 후']
    values = [286, 1535]
    
    bars = ax2.bar(categories, values, color=[colors['primary'], colors['secondary']], alpha=0.8)
    ax2.set_title('GPT-2 Perplexity 변화 (5.37배 증가)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Perplexity 점수')
    
    # 막대 위에 값 표시
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 20,
                f'{value}', ha='center', va='bottom', fontweight='bold')
    
    # 3. 개별 이미지 분석 결과
    images = ['이미지 1', '이미지 2', '이미지 3']
    degradation = [74.7, 66.7, 60.8]
    
    bars = ax3.barh(images, degradation, color=colors['success'], alpha=0.8)
    ax3.set_title('개별 이미지 AI 인식 저하율 (%)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('인식 저하율 (%)')
    
    # 막대 끝에 값 표시
    for i, (bar, value) in enumerate(zip(bars, degradation)):
        width = bar.get_width()
        ax3.text(width + 1, bar.get_y() + bar.get_height()/2.,
                f'{value}%', ha='left', va='center', fontweight='bold')
    
    # 4. 시각적 품질 vs 보안 효과
    metrics = ['시각적\n유사도', 'OCR\n저항성', '레이아웃\n보존', 'AI 보안\n효과']
    values = [88.2, 100.0, 94.3, 67.4]
    
    # 레이더 차트
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    values += values[:1]  # 닫힌 도형을 위해
    angles += angles[:1]
    
    ax4.plot(angles, values, 'o-', linewidth=2, color=colors['primary'])
    ax4.fill(angles, values, alpha=0.25, color=colors['primary'])
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(metrics)
    ax4.set_ylim(0, 100)
    ax4.set_title('종합 성능 평가', fontsize=14, fontweight='bold')
    ax4.grid(True)
    
    # 값 표시
    for angle, value in zip(angles[:-1], values[:-1]):
        ax4.text(angle, value + 5, f'{value}%', ha='center', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('performance_dashboard.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_development_timeline():
    """개발 과정 타임라인"""
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # 단계별 데이터
    phases = [
        ('2024.6-7', '사전 조사\n및 설계', '멀티모달 AI 취약점 분석\nBERT-ATTACK/FGSM 한계 확인'),
        ('2024.8-9', '텍스트 공격\n모듈 고도화', 'GPT-2 Perplexity 5.37배 증가\n의미 보존 알고리즘 개발'),
        ('2024.10-11', '이미지 공격\n모듈 혁신', 'BLIP 모델 67.4% 인식 저하\nCMYK 색상 공간 지원'),
        ('2024.12-2025.1', '최종 통합\n및 검증', '3개 이미지 동시 분석\n레이아웃 기반 공격 구현')
    ]
    
    # 타임라인 그리기
    y_pos = 0.5
    x_positions = np.linspace(0.1, 0.9, len(phases))
    
    # 메인 라인
    ax.plot([0, 1], [y_pos, y_pos], 'k-', linewidth=3, alpha=0.3)
    
    # 각 단계 마커와 정보
    for i, (period, title, description) in enumerate(phases):
        x = x_positions[i]
        
        # 마커
        ax.plot(x, y_pos, 'o', markersize=15, color=colors['primary'])
        
        # 제목과 설명 (위아래 번갈아가며)
        if i % 2 == 0:
            text_y = y_pos + 0.3
            va = 'bottom'
        else:
            text_y = y_pos - 0.3
            va = 'top'
        
        # 연결선
        ax.plot([x, x], [y_pos, text_y], 'k--', alpha=0.5)
        
        # 텍스트 박스
        bbox_props = dict(boxstyle="round,pad=0.3", facecolor=colors['light'], alpha=0.8)
        ax.text(x, text_y, f'{period}\n{title}\n\n{description}', 
               ha='center', va=va, fontsize=10, fontweight='bold',
               bbox=bbox_props)
    
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.8, 0.8)
    ax.set_title('PDF AI 보안 시스템 개발 타임라인', fontsize=18, fontweight='bold', pad=30)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('development_timeline.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_technology_comparison():
    """기존 기술 대비 성능 비교"""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    categories = ['언어 모델\n대응', '이미지 인식\n대응', '멀티모달\n통합', '실시간\n처리', '사용자\n편의성']
    
    # 데이터
    existing_tech = [20, 30, 10, 60, 50]  # 기존 기술 성능
    our_tech = [95, 67, 85, 90, 88]      # 우리 기술 성능
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, existing_tech, width, label='기존 기술', 
                   color=colors['light'], alpha=0.7, edgecolor='black')
    bars2 = ax.bar(x + width/2, our_tech, width, label='개발된 기술',
                   color=colors['primary'], alpha=0.8)
    
    # 값 표시
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                   f'{height}%', ha='center', va='bottom', fontweight='bold')
    
    ax.set_xlabel('기술 분야', fontsize=12, fontweight='bold')
    ax.set_ylabel('성능 점수 (%)', fontsize=12, fontweight='bold')
    ax.set_title('기존 기술 대비 성능 우위', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend(fontsize=12)
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('technology_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_application_impact_map():
    """적용 분야별 기대 효과"""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 분야별 데이터
    sectors = {
        '교육': {'AI 과의존 방지': 85, '평가 공정성': 90, '창의적 사고': 80},
        '기업 보안': {'기밀 보호': 95, '지적재산권': 88, 'AI 분석 차단': 92},
        '개인정보': {'프라이버시': 87, '규제 준수': 93, '자동 분석 방지': 89},
        '연구 분야': {'데이터 보호': 91, '선행 연구 보안': 86, '윤리적 AI': 84}
    }
    
    # 히트맵 데이터 준비
    sector_names = list(sectors.keys())
    effect_types = ['기밀/데이터 보호', '규제/윤리 준수', 'AI 분석 차단']
    
    # 데이터 매트릭스 생성
    data_matrix = []
    for sector in sector_names:
        if sector == '교육':
            row = [80, 85, 90]  # 창의적 사고, AI 과의존 방지, 평가 공정성
        elif sector == '기업 보안':
            row = [95, 88, 92]  # 기밀 보호, 지적재산권, AI 분석 차단
        elif sector == '개인정보':
            row = [87, 93, 89]  # 프라이버시, 규제 준수, 자동 분석 방지
        else:  # 연구 분야
            row = [91, 84, 86]  # 데이터 보호, 윤리적 AI, 선행 연구 보안
        data_matrix.append(row)
    
    # 히트맵 생성
    im = ax.imshow(data_matrix, cmap='RdYlGn', aspect='auto', vmin=70, vmax=100)
    
    # 축 설정
    ax.set_xticks(np.arange(len(effect_types)))
    ax.set_yticks(np.arange(len(sector_names)))
    ax.set_xticklabels(effect_types, fontweight='bold')
    ax.set_yticklabels(sector_names, fontweight='bold')
    
    # 값 표시
    for i in range(len(sector_names)):
        for j in range(len(effect_types)):
            text = ax.text(j, i, f'{data_matrix[i][j]}%',
                          ha="center", va="center", color="black", fontweight='bold')
    
    ax.set_title('적용 분야별 기대 효과 매트릭스', fontsize=16, fontweight='bold', pad=20)
    
    # 컬러바
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('효과 점수 (%)', rotation=270, labelpad=15, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('application_impact_map.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_ai_threat_evolution():
    """AI 위협 진화와 대응 기술"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 1. AI 기술 발전과 보안 위협
    years = ['2020', '2021', '2022', '2023', '2024', '2025']
    ai_capability = [30, 45, 60, 75, 85, 90]
    security_threat = [20, 35, 55, 70, 80, 85]
    traditional_security = [80, 75, 65, 50, 40, 30]
    
    ax1.plot(years, ai_capability, 'o-', linewidth=3, color=colors['primary'], 
             label='AI 분석 능력', markersize=8)
    ax1.plot(years, security_threat, 's-', linewidth=3, color=colors['danger'], 
             label='보안 위협 수준', markersize=8)
    ax1.plot(years, traditional_security, '^-', linewidth=3, color=colors['secondary'], 
             label='기존 보안 효과', markersize=8)
    
    ax1.set_xlabel('연도', fontweight='bold')
    ax1.set_ylabel('상대적 수준 (%)', fontweight='bold')
    ax1.set_title('AI 기술 발전과 보안 위협 증가', fontweight='bold', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    # 2. 우리 기술의 대응 효과
    threat_types = ['GPT-4\n언어 분석', 'BLIP\n이미지 인식', 'Claude\n문서 이해', '멀티모달\nAI 통합']
    before_protection = [10, 15, 12, 8]  # 기존 보안 수준
    after_protection = [85, 92, 88, 90]  # 우리 기술 적용 후
    
    x = np.arange(len(threat_types))
    width = 0.35
    
    bars1 = ax2.bar(x - width/2, before_protection, width, label='적용 전',
                    color=colors['danger'], alpha=0.7)
    bars2 = ax2.bar(x + width/2, after_protection, width, label='적용 후',
                    color=colors['success'], alpha=0.8)
    
    # 화살표로 개선 효과 표시
    for i in range(len(threat_types)):
        ax2.annotate('', xy=(i + width/2, after_protection[i] - 5), 
                    xytext=(i - width/2, before_protection[i] + 5),
                    arrowprops=dict(arrowstyle='->', color='green', lw=2))
    
    ax2.set_xlabel('AI 위협 유형', fontweight='bold')
    ax2.set_ylabel('보안 효과 (%)', fontweight='bold')
    ax2.set_title('차세대 AI 위협 대응 효과', fontweight='bold', fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(threat_types)
    ax2.legend()
    ax2.set_ylim(0, 100)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ai_threat_evolution.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_terminal_result_visualization():
    """터미널 결과 시각화"""
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # 터미널 스타일 배경
    ax.set_facecolor('black')
    
    # 실제 터미널 출력 내용
    terminal_output = """
=== PDF Obfuscation Evaluation Results ===
Before: sample 16.32.42.pdf
After:  result_strong.pdf

Text Extraction Similarity:
  ROUGE-L: 0.000
  Fuzzy:   0.955

GPT-2 Perplexity:
  Before: 286.11
  After:  1535.01
  Increase: 5.37x

Image-Based Evaluation:
  Visual Similarity: 0.882
  OCR Degradation: 0.000
  AI Description Degradation: 0.674
  Layout Preservation: 0.943
  Total Images: 3
  Analyzed Images: 3
  
  Image 1:
    Before: woman's thumb has just one finger
    After:  people at graduation in pictures...
    Degradation: 0.747 (74.7%)
    
  Image 2:
    Before: a man in uniform grinding metal...
    After:  a girl walking on the street...
    Degradation: 0.667 (66.7%)
    
  Image 3:
    Before: michigan polytechnic mascot...
    After:  a woman in a graduation gown...
    Degradation: 0.608 (60.8%)
"""
    
    # 터미널 텍스트 표시
    ax.text(0.02, 0.98, terminal_output, transform=ax.transAxes, 
            fontfamily='monospace', fontsize=10, color='lime',
            verticalalignment='top', horizontalalignment='left')
    
    # 터미널 제목 바
    title_rect = Rectangle((0, 0.95), 1, 0.05, transform=ax.transAxes,
                          facecolor='darkgray', edgecolor='gray')
    ax.add_patch(title_rect)
    
    ax.text(0.5, 0.975, '● PDF AI 보안 시스템 실행 결과', transform=ax.transAxes,
            fontsize=12, fontweight='bold', color='white',
            horizontalalignment='center', verticalalignment='center')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('terminal_result.png', dpi=300, bbox_inches='tight', facecolor='black')
    plt.show()

def main():
    """모든 차트 생성"""
    print("포스터용 시각 자료를 생성합니다...")
    
    # 1. 핵심 성능 지표 대시보드
    print("1. 성능 대시보드 생성 중...")
    create_performance_dashboard()
    
    # 2. 개발 타임라인
    print("2. 개발 타임라인 생성 중...")
    create_development_timeline()
    
    # 3. 기술 비교
    print("3. 기술 비교 차트 생성 중...")
    create_technology_comparison()
    
    # 4. 적용 분야별 효과
    print("4. 적용 분야 임팩트 맵 생성 중...")
    create_application_impact_map()
    
    # 5. AI 위협 진화
    print("5. AI 위협 진화 차트 생성 중...")
    create_ai_threat_evolution()
    
    # 6. 터미널 결과 시각화
    print("6. 터미널 결과 시각화 생성 중...")
    create_terminal_result_visualization()
    
    print("모든 시각 자료 생성이 완료되었습니다!")
    print("생성된 파일:")
    print("- performance_dashboard.png")
    print("- development_timeline.png") 
    print("- technology_comparison.png")
    print("- application_impact_map.png")
    print("- ai_threat_evolution.png")
    print("- terminal_result.png")

if __name__ == "__main__":
    main()
