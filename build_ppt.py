"""Build the 12-slide widescreen 16:9 final project presentation (RL_Project_Report.pptx)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT_DIR / "results" / "figures"
OUT_PATH = ROOT_DIR / "RL_Project_Report.pptx"

FONT_MAIN = "Malgun Gothic"
NAVY = RGBColor(0x1B, 0x2A, 0x4A)
SLATE = RGBColor(0x2C, 0x5F, 0x8A)
CRIMSON = RGBColor(0xC0, 0x39, 0x2B)
TEAL = RGBColor(0x16, 0x7A, 0x6B)
ICE_BG = RGBColor(0xF4, 0xF6, 0xFA)
CARD_BORDER = RGBColor(0xD5, 0xDE, 0xEB)
ROW_ALT = RGBColor(0xF2, 0xF5, 0xFA)
ROW_HI = RGBColor(0xFD, 0xED, 0xEC)
ROW_HI_SOFT = RGBColor(0xEB, 0xF5, 0xFB)
TEXT_DARK = RGBColor(0x20, 0x26, 0x30)
TEXT_MUTED = RGBColor(0x5B, 0x67, 0x78)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_BLUE_TXT = RGBColor(0xC5, 0xD6, 0xEE)

TOTAL_SLIDES = 12


def new_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def add_header_footer(slide, title: str, section: str, slide_num: int) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.84))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.84), Inches(13.333), Inches(0.04))
    accent.fill.solid()
    accent.fill.fore_color.rgb = CRIMSON
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.14), Inches(9.6), Inches(0.56))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT_MAIN
    r.font.size = Pt(21)
    r.font.bold = True
    r.font.color.rgb = WHITE

    sb = slide.shapes.add_textbox(Inches(9.9), Inches(0.24), Inches(3.0), Inches(0.4))
    stf = sb.text_frame
    sp = stf.paragraphs[0]
    sp.alignment = PP_ALIGN.RIGHT
    sr = sp.add_run()
    sr.text = section
    sr.font.name = FONT_MAIN
    sr.font.size = Pt(11)
    sr.font.bold = True
    sr.font.color.rgb = LIGHT_BLUE_TXT

    fline = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(7.12), Inches(12.43), Inches(0.015))
    fline.fill.solid()
    fline.fill.fore_color.rgb = CARD_BORDER
    fline.line.fill.background()

    fl = slide.shapes.add_textbox(Inches(0.45), Inches(7.16), Inches(9.5), Inches(0.28))
    fp = fl.text_frame.paragraphs[0]
    fr = fp.add_run()
    fr.text = "Cost-Aware Active Visual Defect Inspection with RL (KolektorSDD2 · Clean 1,981/350/1,004 Split)"
    fr.font.name = FONT_MAIN
    fr.font.size = Pt(9)
    fr.font.color.rgb = TEXT_MUTED

    fr_box = slide.shapes.add_textbox(Inches(11.3), Inches(7.16), Inches(1.58), Inches(0.28))
    frp = fr_box.text_frame.paragraphs[0]
    frp.alignment = PP_ALIGN.RIGHT
    frr = frp.add_run()
    frr.text = f"{slide_num} / {TOTAL_SLIDES}"
    frr.font.name = FONT_MAIN
    frr.font.size = Pt(9.5)
    frr.font.bold = True
    frr.font.color.rgb = NAVY


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: Sequence[Tuple[str, str]],
    header_color: RGBColor = SLATE,
    bg_color: RGBColor = ICE_BG,
    body_pt: float = 11.2,
    title_pt: float = 12.5,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1.0)

    hdr = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.40)
    )
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = header_color
    hdr.line.fill.background()

    htb = slide.shapes.add_textbox(Inches(left + 0.14), Inches(top + 0.05), Inches(width - 0.28), Inches(0.30))
    hp = htb.text_frame.paragraphs[0]
    hr = hp.add_run()
    hr.text = title
    hr.font.name = FONT_MAIN
    hr.font.size = Pt(title_pt)
    hr.font.bold = True
    hr.font.color.rgb = WHITE

    btb = slide.shapes.add_textbox(
        Inches(left + 0.16), Inches(top + 0.48), Inches(width - 0.30), Inches(height - 0.56)
    )
    tf = btb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(4.5)
        p.line_spacing = 1.16
        if lead:
            r1 = p.add_run()
            r1.text = f"• {lead}: " if body else f"• {lead}"
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(body_pt)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
        if body:
            r2 = p.add_run()
            r2.text = body if lead else f"• {body}"
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(body_pt)
            r2.font.color.rgb = TEXT_DARK


def add_kpi_banner(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    accent: RGBColor = CRIMSON,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = accent
    box.line.width = Pt(1.6)

    tb = slide.shapes.add_textbox(Inches(left + 0.08), Inches(top + 0.06), Inches(width - 0.16), Inches(height - 0.10))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = value
    r1.font.name = FONT_MAIN
    r1.font.size = Pt(16.5)
    r1.font.bold = True
    r1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = FONT_MAIN
    r2.font.size = Pt(9.2)
    r2.font.color.rgb = TEXT_MUTED


def add_image_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def style_table(
    table,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    font_size: float = 10.5,
    highlight_rows: Optional[set] = None,
    soft_highlight_rows: Optional[set] = None,
) -> None:
    highlight_rows = highlight_rows or set()
    soft_highlight_rows = soft_highlight_rows or set()

    for idx, w in enumerate(col_widths):
        table.columns[idx].width = Inches(w)

    for c_idx, text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = text
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for r_idx, row_vals in enumerate(rows):
        is_hi = r_idx in highlight_rows
        is_soft = r_idx in soft_highlight_rows
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            if is_hi:
                cell.fill.fore_color.rgb = ROW_HI
            elif is_soft:
                cell.fill.fore_color.rgb = ROW_HI_SOFT
            else:
                cell.fill.fore_color.rgb = ROW_ALT if r_idx % 2 == 1 else WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = is_hi or (c_idx == 0 and is_soft)
            r.font.color.rgb = CRIMSON if (is_hi and c_idx in (0, 1, 2, 5, 6)) else TEXT_DARK


def build_deck() -> None:
    prs = new_presentation()
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Cover
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    vbar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.72), Inches(1.15), Inches(0.11), Inches(3.25))
    vbar.fill.solid()
    vbar.fill.fore_color.rgb = CRIMSON
    vbar.line.fill.background()

    t_tag = s1.shapes.add_textbox(Inches(1.05), Inches(1.15), Inches(11.0), Inches(0.45))
    tr = t_tag.text_frame.paragraphs[0].add_run()
    tr.text = "REINFORCEMENT LEARNING FINAL PROJECT  |  INDUSTRIAL ACTIVE VISION"
    tr.font.name = FONT_MAIN
    tr.font.size = Pt(12)
    tr.font.bold = True
    tr.font.color.rgb = LIGHT_BLUE_TXT

    t_main = s1.shapes.add_textbox(Inches(1.05), Inches(1.65), Inches(11.6), Inches(1.75))
    t_main.text_frame.word_wrap = True
    mp = t_main.text_frame.paragraphs[0]
    mp.line_spacing = 1.15
    mr = mp.add_run()
    mr.text = "Cost-Aware Active Visual Defect Inspection\nwith Reinforcement Learning"
    mr.font.name = FONT_MAIN
    mr.font.size = Pt(36)
    mr.font.bold = True
    mr.font.color.rgb = WHITE

    t_sub = s1.shapes.add_textbox(Inches(1.05), Inches(3.52), Inches(11.4), Inches(0.85))
    t_sub.text_frame.word_wrap = True
    sr = t_sub.text_frame.paragraphs[0].add_run()
    sr.text = "Explicit Spatial-Memory 기반 Coarse-to-Fine 산업 표면 결함 탐지\n(KolektorSDD2 정제 분할 3,335장 · PyTorch From-Scratch Double DQN & PPO · 5-Seed On-Demand 검증)"
    sr.font.name = FONT_MAIN
    sr.font.size = Pt(15)
    sr.font.color.rgb = LIGHT_BLUE_TXT

    pills = [
        ("94.8% 패치 절감", "평균 1.66 / 32 패치만 관찰 (λ=0.03)"),
        ("88.2% 연산량 절감", "10.60M vs 전수검사 89.72M MACs (4.5× 고속)"),
        ("Macro F1 0.8712", "± 0.0120 (5 Seeds, FPR 1.48% · Bal Acc 0.842)"),
    ]
    for i, (pv, pl) in enumerate(pills):
        px = 1.05 + i * 3.85
        pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(px), Inches(4.75), Inches(3.55), Inches(0.95))
        pill.adjustments[0] = 0.12
        pill.fill.solid()
        pill.fill.fore_color.rgb = SLATE
        pill.line.color.rgb = LIGHT_BLUE_TXT
        pill.line.width = Pt(1.0)
        ptb = s1.shapes.add_textbox(Inches(px + 0.12), Inches(4.85), Inches(3.31), Inches(0.75))
        pp1 = ptb.text_frame.paragraphs[0]
        pp1.alignment = PP_ALIGN.CENTER
        pr1 = pp1.add_run()
        pr1.text = pv
        pr1.font.name = FONT_MAIN
        pr1.font.size = Pt(17)
        pr1.font.bold = True
        pr1.font.color.rgb = WHITE
        pp2 = ptb.text_frame.add_paragraph()
        pp2.alignment = PP_ALIGN.CENTER
        pr2 = pp2.add_run()
        pr2.text = pl
        pr2.font.name = FONT_MAIN
        pr2.font.size = Pt(10.0)
        pr2.font.color.rgb = LIGHT_BLUE_TXT

    info_box = s1.shapes.add_textbox(Inches(1.05), Inches(6.05), Inches(11.5), Inches(1.05))
    info_box.text_frame.word_wrap = True
    ir1 = info_box.text_frame.paragraphs[0].add_run()
    ir1.text = "발표자 (1인 단독 수행):  20231614  채동혁"
    ir1.font.name = FONT_MAIN
    ir1.font.size = Pt(14)
    ir1.font.bold = True
    ir1.font.color.rgb = WHITE

    ip2 = info_box.text_frame.add_paragraph()
    ip2.space_before = Pt(4)
    ir2 = ip2.add_run()
    ir2.text = "GitHub Repository:  https://github.com/C-DH/rl-active-defect-inspection"
    ir2.font.name = FONT_MAIN
    ir2.font.size = Pt(12.5)
    ir2.font.color.rgb = LIGHT_BLUE_TXT

    # =========================================================================
    # SLIDE 2: Background & Motivation
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_footer(s2, "1. 연구 배경 및 문제 정의", "MOTIVATION", 2)

    add_card(
        s2, 0.45, 1.05, 6.0, 5.85,
        "산업 표면 검사의 연산 병목과 핵심 질문",
        [
            ("고해상도 전수 검사의 비용", "산업 표면 결함(스크래치·크랙)은 미세하여 512×256 고해상도가 필수이나, 32개 패치를 매번 100% 스캔하면 89.72M MACs · 19.55ms/img(CPU Batch=1)의 높은 비용 발생."),
            ("저해상도 단독 판정의 한계", "64×32 저해상도 전체 뷰만으로 판정(Global-Only)하면 빠르지만(1.43M MACs), 미세 균열을 놓쳐 미검출률(FNR)이 44.5%까지 급증(Macro F1 0.8145)."),
            ("핵심 연구 질문 (Coarse-to-Fine)", "\"저해상도 전체 뷰로 의심 위치를 먼저 파악하고, 극소수의 고해상도 패치만 선택적으로 확대(Zoom-in)한 뒤 스스로 멈춰 판정할 수 있을까?\""),
            ("순차 의사결정(POMDP) 정식화", "어느 패치를 볼지(Where)와 언제 검사를 종료할지(When to Stop)를 스텝 비용(λ)과 오판 페널티 균형 하에 강화학습으로 최적화."),
        ],
        header_color=NAVY, body_pt=11.8,
    )

    add_card(
        s2, 6.75, 1.05, 6.13, 3.55,
        "선행연구 대비 본 연구의 차별성 (Novelty)",
        [
            ("실제 산업 결함 도메인 특화", "GFNet·PatchDrop·AdaGlimpse 등 기존 Active Vision은 자연 이미지(ImageNet) 분류에 치중 → 실제 금속 표면 결함(KolektorSDD2)의 클래스 불균형(89:11)과 비대칭 오판 비용 반영."),
            ("경량 CNN + 51ch 명시적 공간 메모리", "무거운 VLM이나 학습이 불안정한 RNN/GRU 대신, 8×4 공간 그리드에 방문 이력과 전역 위치 단서를 정렬 결합한 비순환 RL 정책망 설계."),
            ("엄밀한 실측 및 통계 검증", "캐시 가속 학습과 On-Demand 실시간 크롭 평가를 분리(합성 테스트 <1e-5, 실측 Val 확률 오차 7.45e-7·특징 z 최대 2.29e-5), 비-Global Conv/Linear MACs 정렬 및 Paired t-CI 검증."),
        ],
        header_color=SLATE, body_pt=11.0,
    )

    add_card(
        s2, 6.75, 4.80, 6.13, 2.10,
        "프로젝트 구현 원칙 및 검증 무결성",
        [
            ("100% PyTorch 직접 구현", "Stable-Baselines3 등 외부 RL 라이브러리 없이 Double DQN·PPO·환경·평가 파이프라인을 처음부터 구현."),
            ("자동 단위·회귀 테스트 23/23 통과", "데이터 누출 제로, (copy) 파일 필터링, Val ID 보존, 4종 smoke 조합 격리, 중복 시드 사전 차단 등 pytest 23종 전수 통과."),
        ],
        header_color=TEAL, body_pt=11.0,
    )

    # =========================================================================
    # SLIDE 3: Dataset & Preprocessing
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_footer(s3, "2. 데이터셋 정제 및 누출 방지 전처리 프로토콜", "DATASET & PREPROCESSING", 3)

    t3_shape = s3.shapes.add_table(4, 5, Inches(0.45), Inches(1.08), Inches(12.43), Inches(1.92))
    style_table(
        t3_shape.table,
        ["Split (KolektorSDD2 공식 3,335장)", "총 이미지 수", "정상 (Good)", "불량 (Defect)", "활용 범위 및 평가 규율"],
        [
            ["Train (공식 Train의 85%)", "1,981장", "1,772 (89.5%)", "209 (10.5%)", "Stage 1 인코더 학습, Stage 2 RL 학습 (4종 반전 증강: 7,924뷰)"],
            ["Validation (공식 Train의 15%)", "350장", "313 (89.4%)", "37 (10.6%)", "Stage 1/2 체크포인트 선정, 베이스라인 임계값(τ) 튜닝"],
            ["Test (공식 Test 100% 격리)", "1,004장", "894 (89.0%)", "110 (11.0%)", "학습·체크포인트 선정 미사용, 최종 On-Demand 평가 전용*"],
        ],
        [2.85, 1.35, 1.75, 1.75, 4.73],
        font_size=10.5,
        soft_highlight_rows={2},
    )

    add_card(
        s3, 0.45, 3.18, 6.05, 3.65,
        "원본 데이터 정제 & 세로형 1:2 표준 격자 정규화",
        [
            ("비정규 (copy) 파일 필터링 & ID 배포", "공식 train/ 내 비정규 파일 2건(10301 (copy).png, 10301_GT (copy).png)을 제거해 2,331+1,004=3,335장 정합성 확보. Val 350 ID는 configs/ksdd2_val_ids.json으로 배포해 100% 재현."),
            ("표준 격자 정규화 (512×256)", "세로형 원본(~230×630)을 패딩 여백 없이 512×256 Bilinear 리사이즈하고, 64×64 패치 32개(8×4 격자)로 분할."),
            ("마스크 정밀 보존 & uint8 최적화", "결함 마스크는 NEAREST 보간 고정, 저해상도 뷰(64×32)는 1/8 Bilinear 다운샘플링. uint8 저장으로 75% RAM 절감."),
        ],
        header_color=NAVY, body_pt=10.6,
    )

    add_card(
        s3, 6.80, 3.18, 6.08, 3.65,
        "라벨 일관성 폴백, 증강 & 사후 설정 투명성",
        [
            ("Y_grid 라벨 & Consistency Fallback", "패치 내 결함 픽셀 합 C_{r,c} ≥ 16이면 1. 불량 이미지인데 모든 패치가 0이면 argmax C_{r,c}(또는 원본 중심 투영 셀)를 1로 강제 할당해 ∑Y_grid ≥ 1 보장."),
            ("기하 보존 4종 반전 증강 (Train 전용)", "비정방형(2:1) 기하를 깨는 90° 회전 대신 수평/수직 반전 4종(none, h, v, hv)만 train에 적용해 7,924개 결정론적 캐시 생성."),
            ("*사후 오검출 개선 설정(Post-hoc)", "DDQN-Tuned(p=0.22, fp=-1.5, 4,000ep)는 초기 v1 Test 오검출 진단이 설계에 반영된 사후 설정이며, 정제 분할 5-seed 전체에서 재학습·검증함."),
        ],
        header_color=SLATE, body_pt=10.8,
    )

    # =========================================================================
    # SLIDE 4: POMDP Environment Design
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_footer(s4, "3. POMDP 환경 설계 (DefectInspectionEnv)", "MDP FORMULATION", 4)

    add_card(
        s4, 0.45, 1.05, 4.0, 5.85,
        "State (S_t): Explicit Spatial-Memory",
        [
            ("① 51ch 공간 텐서 (51×8×4)", "방문 메모리 M_t(35ch) + 전역 공간 맵 F_global_map(16ch)을 8×4 격자에 공간 정렬 결합."),
            ("M_t 35채널 구성", "Ch 0: 방문 마스크 V_t ∈ {0,1}\nCh 1: 패치 결함 확률 p_{r,c}\nCh 2~3: 정규화 좌표 (r/7, c/3)\nCh 4~34: PatchCNN 특징 z_{r,c} (31d)\n(미방문 위치는 0으로 유지)"),
            ("② global_feat (65차원)", "GlobalCNN 전역 벡터 g(64d) + 전역 확률 p_global(1d)."),
            ("③ budget_state (4차원)", "잔여 예산비 (T_max-t)/T_max, 탐색 비율 t/32, 관측 패치 최대·평균 확률."),
        ],
        header_color=NAVY, body_pt=10.8,
    )

    add_card(
        s4, 4.67, 1.05, 4.0, 5.85,
        "Action (A_t) & Action Masking",
        [
            ("Discrete(34) 행동 공간", "a ∈ {0..31}: (r=a//4, c=a%4) 위치의 64×64 고해상도 패치 확대 관찰 (t ← t+1).\na = 32: DECLARE_GOOD (정상 판정 종료).\na = 33: DECLARE_DEFECT (불량 판정 종료)."),
            ("최대 탐색 예산", "기본 T_max = 8 스텝 (전체 32패치 중 최대 25% 이내 탐색 제한)."),
            ("유효 행동 마스킹 (-1e8)", "• 이미 방문한 패치(V_t[r,c]=1)는 False로 차단해 중복 탐색 원천 방지.\n• t == T_max 도달 시 패치 행동(0~31)을 모두 닫고 종료 판정(32, 33)만 허용.\n• DDQN TD-target argmax 및 PPO Categorical 로짓에 동일 적용."),
        ],
        header_color=SLATE, body_pt=10.8,
    )

    add_card(
        s4, 8.88, 1.05, 4.0, 5.85,
        "Reward (R_t) & 검증 체크포인트 규율",
        [
            ("패치 관찰 보상 (First-Hit Only)", "R_t = -λ + β · I(Y_grid[r,c]=1 ∧ H_t=0)\n• λ: 스텝 검사 비용 (0.03 / 0.05 / 0.10)\n• β: 최초 결함 패치 발견 보너스 (+0.2)\n• 에피소드당 1회만 지급해 다중 패치 파밍 방지."),
            ("비대칭 종단 판정 보상", "• TN: +1.0, TP: +1.2, FN: -1.2\n• FP: -1.0 (v1) → -1.5 (Tuned)"),
            ("체크포인트 선정 기준", "Val 350장(89:11)에서 Recall ≥ 0.80 충족 후보 중 Macro F1 + 0.05 × Defect Hit Rate 최대 모델 저장 (미충족 시 무제약 폴백: 35런 중 33런 충족, 2런 폴백)."),
        ],
        header_color=CRIMSON, body_pt=10.6,
    )

    # =========================================================================
    # SLIDE 5: 2-Stage Pipeline & Architecture
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header_footer(s5, "4. 2-Stage 학습 파이프라인 & PyTorch 직접 구현 아키텍처", "ARCHITECTURE", 5)

    stages = [
        ("Stage 1: 시각 표현 사전학습", "GlobalCNN (64×32 → 64d + 16×8×4)\nPatchCNN (64×64 → 31d 직렬 병목)\nWeighted BCE + 0.5·L_grid\n[가중치 동결 & eval() 캐싱]", NAVY),
        ("Explicit Spatial Memory", "방문 메모리 M_t (35×8×4)\n+ 전역 공간 맵 (16×8×4)\n= 51×8×4 공간 상태 텐서\n+ global(65) + budget(4)", SLATE),
        ("Stage 2: From-Scratch RL", "Conv2d(51→64→32) → FC(1024→128)\nConcat(128+65+4=197) → FC(128)\nDDQN: Q(s,a) 34d (Masked TD)\nPPO: Actor 34d + Critic 1d (GAE)", CRIMSON),
        ("On-Demand 실시간 평가", "테스트셋(1,004장) 캐시 미사용\n선택 좌표만 원본 512×256 크롭\n합성 회귀 <1e-5 / 실측 p 7.45e-7\n모델 MACs & CPU Latency 실측", TEAL),
    ]
    for i, (st_title, st_body, st_col) in enumerate(stages):
        sx = 0.45 + i * 3.18
        box = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(sx), Inches(1.08), Inches(2.90), Inches(2.10))
        box.adjustments[0] = 0.05
        box.fill.solid()
        box.fill.fore_color.rgb = ICE_BG
        box.line.color.rgb = st_col
        box.line.width = Pt(1.8)

        sh = s5.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(sx), Inches(1.08), Inches(2.90), Inches(0.40))
        sh.fill.solid()
        sh.fill.fore_color.rgb = st_col
        sh.line.fill.background()
        shtb = s5.shapes.add_textbox(Inches(sx + 0.08), Inches(1.13), Inches(2.74), Inches(0.30))
        sp0 = shtb.text_frame.paragraphs[0]
        sp0.alignment = PP_ALIGN.CENTER
        sr0 = sp0.add_run()
        sr0.text = st_title
        sr0.font.name = FONT_MAIN
        sr0.font.size = Pt(11)
        sr0.font.bold = True
        sr0.font.color.rgb = WHITE

        sbtb = s5.shapes.add_textbox(Inches(sx + 0.12), Inches(1.55), Inches(2.66), Inches(1.56))
        sbtb.text_frame.word_wrap = True
        sp1 = sbtb.text_frame.paragraphs[0]
        sp1.line_spacing = 1.24
        sr1 = sp1.add_run()
        sr1.text = st_body
        sr1.font.name = FONT_MAIN
        sr1.font.size = Pt(9.8)
        sr1.font.color.rgb = TEXT_DARK

        if i < 3:
            arr = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(sx + 2.94), Inches(1.98), Inches(0.20), Inches(0.28))
            arr.fill.solid()
            arr.fill.fore_color.rgb = NAVY
            arr.line.fill.background()

    add_card(
        s5, 0.45, 3.42, 6.05, 3.48,
        "Stage 1 인코더 설계 및 정제 분할 사전학습 성과",
        [
            ("GlobalCNN (1.434M MACs)", "3-Layer Conv(3→16→32→64, s=2) 후 1×1 Conv로 16×8×4 공간 맵 분기. 보조 격자 손실(0.5·L_grid) 적용 → 체크포인트 Val F1 = 0.9092 (τ=0.564 이미지 Val F1 = 0.9067)."),
            ("PatchCNN 직렬 병목 (2.804M MACs)", "Pool(64) → Linear(64→31)+ReLU → z_{r,c} → Linear(31→1) 직렬 병목으로 그래디언트 직접 전달 → 패치 수준 Val F1 = 0.8586 / 이미지 수준 Max-Patch Val F1 = 0.9365 (τ=0.867)."),
            ("2-Stage 분리 이점", "End-to-End RL의 시각 표현 발산을 차단하고, Train/Val 특징 캐시로 35개 5-seed 반복 실험을 안정적으로 고속 수행."),
        ],
        header_color=NAVY, body_pt=10.6,
    )

    add_card(
        s5, 6.80, 3.42, 6.08, 3.48,
        "Stage 2 직접 구현 RL & 무결성 검증 (pytest 23/23 통과)",
        [
            ("Double DQN (src/agents/ddqn.py, 1.6905M MACs)", "ReplayBuffer(50k), Online Net Masked argmax + Target Net 평가 분리로 과대추정 방지, train_freq=4, Smooth-L1 Loss, Grad Clip 5.0."),
            ("PPO (src/agents/ppo.py, 1.6906M MACs)", "Rollout(512 steps), GAE(γ=0.99, λ=0.95), Clipped Surrogate(ε=0.2), Masked Categorical 엔트로피(0.02), Critic 헤드 MACs 별도 계측."),
            ("회귀 테스트 23종 & 캐시-추론 오차 실측", "누출 제로·(copy) 필터·Val ID 보존·4종 smoke 격리·중복 시드 사전 차단 검증. 합성 회귀 오차 <1e-5, 실제 Val 350×32 확률 최대 오차 7.45e-7(특징 z 4셀 최대 2.29e-5, batch-32 vs 단일 패치 연산차)."),
        ],
        header_color=SLATE, body_pt=10.6,
    )

    # =========================================================================
    # SLIDE 6: Experimental Setup, Hyperparameters & Metrics
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header_footer(s6, "5. 실험 셋업, 하이퍼파라미터 및 평가 프로토콜", "EXPERIMENTAL SETUP", 6)

    add_card(
        s6, 0.45, 0.98, 6.05, 2.48,
        "실행 환경, 5-Seed 분산 해석 & 공정 베이스라인",
        [
            ("통일된 평가 환경", "정제 분할(1,981/350/1,004) 기준 Stage 1·Stage 2(35런)·On-Demand 평가 전 과정을 동일 로컬 CPU(Intel i5-11300H)에서 일관 수행."),
            ("5 Seeds 95% Student's t-CI", "고정 Stage 1 인코더·테스트셋 위 5개 시드(42~46, df=4)의 평균 ± 2.776·s/√5 산출 (RL: 학습 시드, Random: 탐색 순서 RNG 시드, 결정론적 베이스라인 n=1)."),
            ("베이스라인 통일 임계값", "Val Macro F1 최대 임계값(τ_global=0.564, τ_patch=0.867) 고정, 비-Global은 run_global_cnn=False로 실행된 학습 모델 Conv/Linear MACs를 정확히 집계."),
        ],
        header_color=NAVY, body_pt=9.8, title_pt=11.8,
    )

    add_card(
        s6, 6.80, 0.98, 6.08, 2.48,
        "평가 지표 & 실제 연산 비용 (MACs / Latency) 산식",
        [
            ("분류·탐색 지표", "Macro F1, Defect Recall, Precision, FPR, Bal Acc, Defect Hit Rate, First-Glimpse Hit Rate(분모=전체 불량 110장), Avg Glimpses(정상/불량)."),
            ("실행된 학습 모델 MACs", "MACs_RL(N) = Global(1.434M) + N·Patch(2.804M) + (N+1)·Policy(DDQN 1.6905M / PPO 1.6906M). Saliency CPU 전처리(Laplacian 등)는 Latency에 포함."),
            ("On-Demand CPU Latency", "--device cpu --warmup_iters 10 (Batch=1, 4스레드, eval_run_meta.json 기록) 조건으로 전체 1,004장 실시간 크롭 Mean/P50/P95(ms) 실측."),
        ],
        header_color=TEAL, body_pt=10.0, title_pt=11.8,
    )

    hp_hdr = s6.shapes.add_textbox(Inches(0.45), Inches(3.56), Inches(12.4), Inches(0.28))
    hpr = hp_hdr.text_frame.paragraphs[0].add_run()
    hpr.text = "주요 학습 하이퍼파라미터 요약 (configs/default.yaml 및 실제 학습 실행 설정 기준)"
    hpr.font.name = FONT_MAIN
    hpr.font.size = Pt(11.5)
    hpr.font.bold = True
    hpr.font.color.rgb = NAVY

    t6_shape = s6.shapes.add_table(5, 5, Inches(0.45), Inches(3.88), Inches(12.43), Inches(3.04))
    style_table(
        t6_shape.table,
        ["단계 / 알고리즘", "최적화 (LR / Batch)", "핵심 RL / 학습 파라미터", "보상 & 샘플링 설정", "학습 길이 & 검증"],
        [
            ["Stage 1: Global / Patch", "AdamW, lr=1e-3, wd=1e-4\nBatch 32 / 128", "Weighted BCE + 0.5·L_grid\n4종 반전 증강(train 전용)", "Pos Weight 자동 균형\n(Global≤20, Patch≤30)", "25 Epochs\nval Macro F1 기준 저장"],
            ["Stage 2: DDQN-v1", "Adam, lr=3e-4\nBatch 64, Clip 5.0", "γ=0.99, Buffer 50k, freq=4\nε: 1.0→0.05 (1,800 ep)", "p_defect=0.35, λ=0.05\nβ=0.2, FP=-1.0", "2,500 ep (eval 250)\nval Score (Rec≥0.80)"],
            ["Stage 2: PPO", "Adam, lr=3e-4\nMinibatch 64, Clip 0.5", "γ=0.99, GAE 0.95, ε=0.2\nRollout 512, 4 Ep, Ent 0.02", "p_defect=0.35, λ=0.03\nMasked Categorical 정책", "2,500 ep (eval 250)\nval Score (Rec≥0.80)"],
            ["Stage 2: DDQN-Tuned", "Adam, lr=3e-4\nBatch 64, Clip 5.0", "γ=0.99, Buffer 50k, freq=4\nε: 1.0→0.05 (1,800 ep)", "p_defect=0.22, FP=-1.5\nλ∈{0.03, 0.05, 0.10}", "4,000 ep (eval 250)\nval Score (Rec≥0.80)"],
        ],
        [2.25, 2.25, 2.95, 2.83, 2.15],
        font_size=10.0,
        highlight_rows={3},
    )

    # =========================================================================
    # SLIDE 7: Exp 1 Main Benchmark Table (Trimmed to 9 crisp core rows, >=10.5pt!)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header_footer(s7, "6. 실험 결과 (Exp 1) — 메인 벤치마크 종합 비교 (Test 1,004장)", "EXP 1: BENCHMARK", 7)

    t7_shape = s7.shapes.add_table(10, 8, Inches(0.45), Inches(1.02), Inches(12.43), Inches(4.52))
    style_table(
        t7_shape.table,
        ["모델 (n=5 Seeds Mean ± 95% CI; *n=1)", "Macro F1", "Recall", "Prec / FPR%", "Bal Acc", "Glimpses\n(정상/불량)", "MACs\n(M)", "CPU Lat\n(Mean/P50)"],
        [
            ["Global-Only (64×32)*", "0.8145", "0.5545", "0.824 / 1.45", "0.7700", "0.00", "1.43", "1.91 / 1.51"],
            ["Random-Glimpse (K=8)", "0.7393 ± 0.018", "0.3636", "0.905 / 0.47", "0.6795", "7.82 (8.0/6.5)", "21.93", "4.88 / 4.67"],
            ["Saliency-Heuristic (K=8)*", "0.8802", "0.6909", "0.905 / 0.89", "0.8410", "7.50 (8.0/3.8)", "21.02", "7.32 / 7.54"],
            ["FullScanBaseline (K=32)*", "0.8972", "0.7636", "0.875 / 1.34", "0.8751", "32.00 (32/32)", "89.72", "19.55 / 19.54"],
            ["PPO (λ=0.03, shaped, 51ch)", "0.8219 ± 0.012", "0.6891", "0.686 / 4.05", "0.8243", "0.23 (0.1/1.2)", "4.16", "3.06 / 2.39"],
            ["DDQN-v1 (λ=0.05, p=0.35)", "0.8638 ± 0.009", "0.7273", "0.790 / 2.42", "0.8516", "1.93 (1.8/3.3)", "11.80", "4.67 / 3.70"],
            ["DDQN-Tuned (λ=0.10)", "0.8677 ± 0.027", "0.7236", "0.817 / 2.19", "0.8509", "0.73 (0.5/2.5)", "6.39", "3.22 / 2.37"],
            ["DDQN-Tuned (λ=0.05)", "0.8684 ± 0.012", "0.7145", "0.830 / 1.95", "0.8475", "1.96 (1.7/4.2)", "11.93", "4.67 / 3.84"],
            ["DDQN-Tuned (λ=0.03)", "0.8712 ± 0.012", "0.6982", "0.855 / 1.48", "0.8417", "1.66 (1.3/4.6)", "10.60", "4.37 / 3.39"],
        ],
        [3.15, 1.62, 0.90, 1.42, 0.90, 1.64, 0.92, 1.88],
        font_size=10.5,
        highlight_rows={8},
        soft_highlight_rows={2, 3, 6, 7},
    )

    add_kpi_banner(s7, 0.45, 5.72, 2.95, 1.15, "88.2% MACs 절감", "89.72M → 10.60M (λ=0.03)\n패치 94.8% 절감 · CPU 4.5× 고속", CRIMSON)
    add_kpi_banner(s7, 3.61, 5.72, 2.95, 1.15, "92.9% MACs (λ=0.10)", "평균 0.73패치 · 6.39M MACs\nCPU 3.22ms (FullScan 대비 6.1×)", NAVY)
    add_kpi_banner(s7, 6.77, 5.72, 2.95, 1.15, "Saliency K=8 대비 효율", "F1 0.871 vs 0.880 · Rec 69.8 vs 69.1%\n패치 4.5×(1.66 vs 7.50)·지연 1.7× 절감", SLATE)
    add_kpi_banner(s7, 9.93, 5.72, 2.95, 1.15, "Recall Trade-off", "FullScan F1의 97.1% 유지하며\nRecall -4.0~-6.5%p 트레이드오프", TEAL)

    fn = s7.shapes.add_textbox(Inches(0.45), Inches(6.89), Inches(12.43), Inches(0.22))
    fr = fn.text_frame.paragraphs[0].add_run()
    fr.text = "* Always-Good(F1 0.4710, MACs 0.00M, CPU Lat 0.03ms) 및 Saliency K=1/2/4 전체 표는 README.md 참조. 모든 모델은 OMP_NUM_THREADS=4 CPU(Batch=1) 동시 실측."
    fr.font.name = FONT_MAIN
    fr.font.size = Pt(8.5)
    fr.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 8: Exp 2 Cost-Performance Trade-off
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header_footer(s8, "7. 실험 결과 (Exp 2) — 검사 비용(λ) Cost–Performance Trade-off", "EXP 2: TRADE-OFF", 8)

    add_image_fit(s8, FIG_DIR / "pareto_tradeoff.png", 0.45, 0.96, 12.43, 4.30)

    add_card(
        s8, 0.45, 5.36, 6.05, 1.64,
        "저예산(0.7~2회) 구간에서 휴리스틱 크게 상회",
        [
            ("1~2회 구간 우위", "Saliency K=1(F1 0.778, Rec 42.7%)·K=2(F1 0.822, Rec 51.8%) 대비 DDQN-Tuned(0.73~1.96회)는 F1 0.868~0.871, Recall 69.8~72.4% (+18~30%p)."),
            ("동일 MACs 구간 비교", "Saliency K=4(10.71M, Rec 63.6%)와 동일한 10.60M(λ=0.03)에서 Recall +6.2%p·F1 +0.52%p 우위, λ=0.10은 6.39M으로 Recall 72.4% 달성."),
        ],
        header_color=CRIMSON, body_pt=10.0, title_pt=11.5,
    )

    add_card(
        s8, 6.80, 5.36, 6.08, 1.64,
        "적응형 조기 종료(Adaptive Early Stopping) & 한계",
        [
            ("정상/불량 차등 탐색", "Saliency K=8은 정상에도 7.96회를 소모하는 반면, DDQN-Tuned(λ=0.03)는 정상 1.30회 조기 종료·불량 4.58회(3.5×) 집중 투자(λ=0.10은 0.51 vs 2.47, 4.8×)."),
            ("FullScan 대비 트레이드오프", "전수 검사(32회, 89.7M) 대비 극적인 연산·지연 절감을 얻는 대신, 미세 결함에서의 Recall 4.0~6.5%p 감소가 핵심 trade-off로 확인됨."),
        ],
        header_color=NAVY, body_pt=10.0, title_pt=11.5,
    )

    # =========================================================================
    # SLIDE 9: Exp 3 Ablation Study & Convergence
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header_footer(s9, "8. 실험 결과 (Exp 3) — Ablation Study 및 Paired Seed 통계", "EXP 3: ABLATION", 9)

    add_image_fit(s9, FIG_DIR / "learning_curves.png", 0.40, 0.96, 7.65, 2.98)
    add_image_fit(s9, FIG_DIR / "ablation_bars.png", 0.40, 4.02, 7.65, 2.98)

    t9_shape = s9.shapes.add_table(4, 5, Inches(8.22), Inches(1.02), Inches(4.66), Inches(1.88))
    style_table(
        t9_shape.table,
        ["DDQN-Tuned (λ=0.05)", "F1", "Rec", "Hit", "1st-Hit"],
        [
            ["Full (Shaped+Map)", "0.868", "0.715", "0.522", "0.253"],
            ["w/o Shaping (Sparse)", "0.862", "0.680", "0.298", "0.120"],
            ["w/o SpatialMap (Zero)", "0.824", "0.655", "0.456", "0.115"],
        ],
        [2.02, 0.66, 0.64, 0.64, 0.70],
        font_size=9.8,
        highlight_rows={0},
    )

    add_card(
        s9, 8.22, 3.06, 4.66, 3.92,
        "Paired 5-Seed Delta (차이 = Full − 제거, p<0.05)",
        [
            ("Global Spatial Map 사용 시 (vs 16ch 0-마스킹)", "51ch 내 16ch 공간 맵을 포함할 때:\n• Macro F1: +0.0448 ± 0.0255 (유의)\n• Recall: +0.0600 ± 0.0533 (유의)\n• 1st-Hit: +0.1382 ± 0.0620 (2.2×, 유의)\n• Glimpses: -2.00 ± 1.46 (-9.0M MACs, 유의)"),
            ("First-Hit Shaping 사용 시 (vs Sparse β=0.0)", "• Defect Hit: +0.2237 ± 0.1641 (유의)\n• 1st-Hit: +0.1327 ± 0.1188 (유의)\n• F1 95% CI 반폭이 기존의 약 1/3로 감소(±0.036→±0.012) 및 전역 지름길(0.73회) 억제."),
            ("지표 정의 주석", "1st-Hit 분모는 0-glimpse 종료 포함 전체 불량 110장."),
        ],
        header_color=SLATE, body_pt=9.5, title_pt=10.8,
    )

    # =========================================================================
    # SLIDE 10: Qualitative Gaze Trajectories
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header_footer(s10, "9. 정성적 분석 — 에이전트 시선 이동 궤적 시각화 (Test Set)", "QUALITATIVE ANALYSIS", 10)

    add_image_fit(s10, FIG_DIR / "trajectory_examples.png", 0.45, 0.96, 12.43, 4.40)

    add_card(
        s10, 0.45, 5.46, 6.05, 1.54,
        "성공 사례 (Success TP: ddqn_tuned_lam0.05_seed42)",
        [
            ("단계별 적응형 탐색 확인", "ID 20118은 Step 1(연두색 박스)에서 즉시 결함 경계를 적중해 1회 만에 DECLARE_DEFECT 종료. ID 20095는 Step 2에서 하단 대형 결함에 적중 후 즉시 종료, ID 20378은 Step 1 적중 후 주변 확인을 거쳐 Step 4에 종료."),
        ],
        header_color=TEAL, body_pt=10.0, title_pt=11.2,
    )

    add_card(
        s10, 6.80, 5.46, 6.08, 1.54,
        "실패 사례 (Failure FN: ID 20139, Steps=5 → DECLARE_GOOD)",
        [
            ("국소 극미세 결함 미검출 분석", "GT 셀 (2,2) 기준 Step 2 (3,2)가 바로 아래 인접 셀까지 접근하고 Step 1 (3,3)·Step 5 (4,2)가 주변을 탐색했으나 정작 (2,2)를 밟지 못한 채 5스텝 후 정상 판정. 64×32 썸네일 해상도의 위치 신호 약화가 유력 가설임."),
        ],
        header_color=CRIMSON, body_pt=10.0, title_pt=11.2,
    )

    # =========================================================================
    # SLIDE 11: In-Depth Discussion & Error Analysis
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header_footer(s11, "10. 심층 토의 — 에러 분석, PPO 조기종료 메커니즘 & 엔지니어링", "DISCUSSION", 11)

    add_card(
        s11, 0.45, 1.05, 4.0, 5.85,
        "① DDQN 과검출(FP) 진단 및 사후 개선",
        [
            ("초기 v1의 과검출 진단", "초기 v1(p=0.35, fp=-1.0, 2,500ep) Test 결과의 과검출 진단이 사후 설정 설계에 반영됨. 정제 분할 v1은 Recall 72.7% 대비 FPR 2.42%·Prec 0.790."),
            ("원인 가설", "테스트 불량률(11%) 대비 높은 학습 오버샘플링(35%)과 약한 FP 페널티(-1.0)가 보수적 과검출 유도."),
            ("동일 분할 Paired 검증 결과", "p=0.22, fp=-1.5, 4,000ep 복합 조정 적용(λ=0.03 vs v1):\n• Precision: 0.790 → 0.855 (+6.6%p, 유의)\n• FPR: 2.42% → 1.48% (5/5 시드 전수 감소)\n• Defect Hit: 0.429 → 0.540 (+11.1%p, 유의)\n*복합 파라미터 변경으로 단일 인과 분리는 향후 과제."),
        ],
        header_color=CRIMSON, body_pt=10.3,
    )

    add_card(
        s11, 4.67, 1.05, 4.0, 5.85,
        "② PPO의 Greedy 0-Glimpse 쏠림 진단",
        [
            ("정량 실측 결과 (Test 1,004, 5 seeds)", "PPO(λ=0.03)는 평균 0.23회만 관찰해 Macro F1(0.8219)과 Defect Hit(0.135)가 DDQN보다 크게 낮음."),
            ("정밀 메커니즘 규명", "초기 상태(t=0)에서 PPO가 종료 행동(GOOD+DEFECT)에 배정한 확률 합은 26.3%에 불과하나, 나머지 ~73.7% 탐색 질량이 32개 패치에 분산되어 평가 시 Greedy argmax를 취하면 전체의 91.1%(정상 96.0% · 불량 51.5%)가 0-glimpse로 즉시 종료됨."),
            ("Off-Policy DDQN과의 대비 (가설)", "Global-Only 정확도 93.8%(F1 0.8145) 환경에서 DDQN은 ReplayBuffer(50k)로 드문 패치 적중 경험을 반복 재학습할 수 있다는 점이 적극 탐색 유지의 유력 가설임(단일 요인 분리 실험은 향후 과제)."),
        ],
        header_color=NAVY, body_pt=10.3,
    )

    add_card(
        s11, 8.88, 1.05, 4.0, 5.85,
        "③ 데이터·평가 감사 및 시스템 최적화",
        [
            ("데이터·평가 무결성 자체 검증", "• 원본 (copy) 2건 필터링 + Val 350 ID 배포(configs/ksdd2_val_ids.json).\n• 비-Global run_global_cnn=False 및 스테이징 저장+eval_run_meta.json 동시 기록.\n• 중복 시드 사전 차단 + 4종 smoke 경로 격리 + pytest 23/23 통과."),
            ("메모리·스레드 엔지니어링", "uint8 이미지 저장(RAM 75% 절감), 특징 캐시 사전 할당(torch.empty)으로 힙 단편화 방지, PyTorch 스레드 제어(OMP_NUM_THREADS)로 CPU/컨테이너 경합 해소."),
        ],
        header_color=TEAL, body_pt=10.3,
    )

    # =========================================================================
    # SLIDE 12: Conclusion & Future Work
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header_footer(s12, "11. 결론 및 향후 연구 방향", "CONCLUSION", 12)

    add_card(
        s12, 0.45, 1.05, 12.43, 3.25,
        "연구 결론 (Key Takeaways)",
        [
            ("커스텀 POMDP & PyTorch 직접 구현·검증 완결", "정제된 공식 KolektorSDD2(1,981/350/1,004) 위에 51채널 명시적 공간 메모리 기반 능동 검사 환경과 Double DQN·PPO를 외부 RL 라이브러리 없이 구현하고 23개 단위·회귀 테스트로 무결성을 검증함."),
            ("비용-성능 트레이드오프 및 실시간 효율 입증", "DDQN-Tuned(λ∈{0.03,0.05,0.10})는 전수 검사 대비 패치 93.9~97.7% · 연산량 86.7~92.9% 절감 및 CPU 추론 4.2~6.1× 가속(3.22~4.67ms vs 19.55ms)을 달성하며 FullScan F1의 97.1%(0.8712 vs 0.8972, Recall -4.0~-6.5%p)를 유지함."),
            ("Paired Seed 통계로 아키텍처·보상 기여 입증", "Global Spatial Map(F1 +4.48%p, Recall +6.00%p, 1st-Hit +13.8%p, Glimpses -2.00회; 전 항목 p<0.05)과 First-Hit Shaping(Hit +22.4%p, 1st-Hit +13.3%p; p<0.05)의 핵심 기여를 5-Seed Paired t-CI로 정량 규명함."),
        ],
        header_color=NAVY, body_pt=11.3,
    )

    add_card(
        s12, 0.45, 4.55, 7.65, 2.35,
        "향후 연구 방향 (Future Work)",
        [
            ("PPO 행동 공간 계층화 / 평가 개선", "종료 여부(Stop vs Inspect)와 패치 좌표(32개)를 분리한 계층 정책(Hierarchical Policy)으로 32-way 확률 분산에 따른 Greedy 0-glimpse 쏠림 해소."),
            ("단일 요인 분리 실험 & End-to-End 미세조정", "p_defect, fp_reward, 학습 길이를 개별 분리 실험하고, GlobalCNN spatial_proj 계층의 제한적 미세조정으로 극미세 결함 Recall 추가 개선."),
            ("연속 시점(Continuous Zoom/Pan) 확장", "이산 8×4 격자를 넘어 연속 좌표 크롭 및 다중 결함 클래스 세그멘테이션으로 확장."),
        ],
        header_color=SLATE, body_pt=10.5,
    )

    ty = s12.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.35), Inches(4.55), Inches(4.53), Inches(2.35))
    ty.adjustments[0] = 0.06
    ty.fill.solid()
    ty.fill.fore_color.rgb = NAVY
    ty.line.fill.background()

    tyb = s12.shapes.add_textbox(Inches(8.55), Inches(4.95), Inches(4.13), Inches(1.60))
    tyb.text_frame.word_wrap = True
    p1 = tyb.text_frame.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = "Thank You"
    r1.font.name = FONT_MAIN
    r1.font.size = Pt(28)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    p2 = tyb.text_frame.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(8)
    r2 = p2.add_run()
    r2.text = "Q & A\n재현 코드·Paired 통계·23개 단위 테스트: README.md 참조"
    r2.font.name = FONT_MAIN
    r2.font.size = Pt(11.0)
    r2.font.color.rgb = LIGHT_BLUE_TXT

    prs.save(str(OUT_PATH))
    print(f"Successfully generated {OUT_PATH} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
