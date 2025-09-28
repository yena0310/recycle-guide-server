from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import shutil
import uuid
import os
import torch
from PIL import Image, ExifTags
import cv2
import numpy as np
from paddleocr import PaddleOCR
import logging
import re
import asyncio
from contextlib import asynccontextmanager

# 전역 변수
model = None
ocr = None

async def load_models():
    """모델을 비동기적으로 로드합니다."""
    global model, ocr
    
    # PaddleOCR 로깅 설정
    logging.getLogger("ppocr").setLevel(logging.ERROR)
    logging.getLogger("paddle").setLevel(logging.ERROR)
    
    try:
        # OCR 모델 로드
        print("🔄 PaddleOCR 로딩 중...")
        ocr = PaddleOCR(
            lang='korean',
            use_angle_cls=True,
            use_gpu=torch.cuda.is_available(),
            show_log=False
        )
        print("✅ PaddleOCR 로드 성공")
        
        # YOLO 모델 로드
        print("🔄 YOLO 모델 로딩 중...")
        if os.path.exists('model/best.pt'):
            model = torch.hub.load('ultralytics/yolov5', 'custom', path='model/best.pt')
            model.conf = 0.5  # 기본 confidence threshold 낮춤
            print("✅ YOLO 모델 로드 성공")
        else:
            print("⚠️ YOLO 모델 파일을 찾을 수 없습니다: model/best.pt")
            
    except Exception as e:
        print(f"❌ 모델 로드 중 오류: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 시작 시 모델 로드
    await load_models()
    yield
    # 종료 시 정리 작업 (필요한 경우)

# FastAPI 앱 생성 (lifespan 추가)
app = FastAPI(lifespan=lifespan)

# CORS 설정 (더 구체적으로 설정)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 프로덕션에서는 구체적인 도메인으로 변경
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

# category 분류 테이블
category_mapping = {
    "무색페트": 1,
    "페트": 2,
    "플라스틱": 2,
    "비닐류": 3,
    "캔류": 4,
    "종이": 5,
    "일반팩": 6,
    "멸균팩": 7,
    "유리": 8
}

# category 가이드
recycle_guide = {
    1: "내용물을 깨끗이 비우고 가능한 압착하여 뚜껑을 닫아 무색페트 전용수거함에 배출해주세요. 전용수거함이 따로 없다면 플라스틱에 배출해주세요.",
    2: "이물질을 제거하여 플라스틱에 배출해주세요.",
    3: "내용물을 비우고 이물질을 제거하여 비닐류에 배출해주세요.",
    4: "내용물을 비우고 가능한 압착한 후 캔류에 배출해주세요.",
    5: "물기에 젖지 않도록 하고, 크기별로 반듯하게 펴서 차곡차곡 쌓은 후 묶어서 종이류에 배출해주세요.",
    6: "내용물은 비우고 가급적 물로 헹군 후 압착하여 종이팩 전용수거함에 배출해주세요. 전용수거함이 따로 없다면 종이류에 배출해주세요.",
    7: "내용물은 비우고 가급적 물로 헹군 후 압착하여 종이팩 전용수거함에 배출해주세요. 전용수거함이 따로 없다면 종이류에 배출해주세요.",
    8: "내용물을 비우고 이물질을 제거하여 유리류에 깨지지 않도록 조심히 배출해주세요. 색상별로 배출이 가능한 경우 분리배출 해주세요.",
}

# com_pack 분류 테이블
com_pack_mapping = {
    "라벨": 1,
    "스트로우": 2,
    "스트로": 2,
    "빨대": 2,
    "리드": 3,
    "주입구": 4,
    "뚜껑": 5,
    "펌프": 6
}

# com_pack 가이드
com_pack_guide = {
    1: "라벨은 제거하여 비닐류에 배출해주세요.",
    2: "빨대는 일반쓰레기에 배출해주세요.",
    3: "리드는 이물질을 제거하여 비닐류에 배출해주세요.",
    4: "주입구는 분리하여 플라스틱에 배출해주세요.",
    5: "뚜껑은 분리하여 {0}에 배출해주세요.",
    6: "펌프는 일반쓰레기에 배출해주세요."
}

# 재질 매핑 테이블
material_mapping = {
    "PP": "플라스틱",
    "PET": "플라스틱",
    "LDPE": "플라스틱",
    "OTHER": "플라스틱",
    "HDPE": "플라스틱",
    "페트": "플라스틱",
    "PS": "플라스틱",
    "철": "철"
}

# 정규화 테이블
normalization_table = {
    "며구패": "멸균팩",
    "주입구 P": "주입구 PP",
    "뚜껑HDPE": "뚜껑 HDPE",
    "주입구아": "주입구 PP",
    "뚜껑DPE": "뚜껑 HDPE",
    "CTHER": "OTHER",
    "비달류": "비닐류",
    "TE": "OTHER",
    "주HE": "OTHER",
    "_": "",
    "플라스티": "플라스틱",
    "스트로우 P": "스트로우 PP",
    "뚜경H야P": "뚜껑 HDPE",
    "라텔5": "라벨 PS",
    "뚜껑철": "뚜껑 철",
    "틀라스터": "플라스틱",
    "OTHEF": "OTHER",
    "캡DP 라켈P": "캡 HDPE 라벨 PS",
    "리드지라를OER": "리드지 라벨 OTHER",
    "리드지라널 이E": "리드지 라벨 OTHER",
    "뚜껑HDPE": "뚜껑 HDPE",
    "뚜꼈철": "뚜껑 철",
    "무색꾀트": "무색페트",
    "F정 LDPE HDP": "뚜껑 LDPE HDPE",
    "HDP?": "HDPE",
    "'무색페트": "무색페트",
    "-": "",
    "외:PP": "외캡 PP",
    "라벨pp": "라벨 PP",
    "캡메트": "캡 페트",
    "뚜껑-철": "뚜껑 철",
    "뚜껑야": "뚜껑 PP",
    "리드:OHER": "리드 OTHER",
    "무색테트": "무색페트",
    "무맥페트": "무색페트",
    "재활용어려움": "",
    "재활용 어려움": "",
    "내캡 LDPE 외 PP": "내캡 LDPE 외캡 PP",
    "무색페트 ,": "무색페트",
    "F정 LDPE": "뚜껑 LDPE",
    "PP 캡 페트": "플라스틱 PP 캡 페트",
    "리드 OHER": "리드 OTHER",
    "플라스틱 PP 재활용 어려움": "플라스틱 PP",
    "스트로우 P": "스트로우 PP",
    "절": "철",
    "이HE": "OTHER",
    "OFTHER": "OTHER",
    "OFER": "OTHER",
    "라발P": "라벨 PET",
    "PPP": "PP",
    "뜨껑": "뚜껑",
    "라열PE": "라벨 PET".
    "뚜껑P": "뚜껑 PP",
    "색페트": "무색페트"
}

def classify_category(text):
    """텍스트에서 category를 분석하고 변수 값을 반환"""
    print(f"🔍 카테고리 분류 중: '{text}'")
    for category, category_id in category_mapping.items():
        if category in text:
            print(f"✅ 카테고리 발견: {category} -> {category_id}")
            return category_id
    print("❌ 카테고리를 찾을 수 없음")
    return 0

def classify_com_pack(component):
    """텍스트에서 com_pack 키워드를 분석하고 해당 번호 리스트를 반환"""
    print(f"🔍 구성요소 분류 중: '{component}'")
    matched_ids = []
    for keyword, pack_id in com_pack_mapping.items():
        if keyword in component:
            matched_ids.append(pack_id)
            print(f"✅ 구성요소 발견: {keyword} -> {pack_id}")
    return matched_ids

def normalize_text_with_priority(text, normalization_table, remove_special_chars=True):
    """정규화 테이블을 우선 적용한 후 나머지 단어를 처리"""
    original_text = text
    
    # 정규화 테이블의 키로 전체 텍스트 매칭을 우선 처리
    for key, value in normalization_table.items():
        if key in text:
            text = text.replace(key, value)

    if remove_special_chars:
        # 특수문자를 빈칸으로 대체
        text = re.sub(r"[^\w\s]", " ", text)

    # 나머지 단어 단위로 정규화 처리
    words = text.split()
    normalized_words = [normalization_table.get(word, word) for word in words]
    normalized_text = " ".join(normalized_words).strip()
    
    if original_text != normalized_text:
        print(f"🔄 텍스트 정규화: '{original_text}' -> '{normalized_text}'")
    
    return normalized_text

def generate_guide(text):
    """텍스트를 분석하여 카테고리와 구성 요소별로 가이드를 생성"""
    print(f"📝 가이드 생성 중: '{text}'")
    
    if not text or text.strip() == "":
        return "텍스트를 인식할 수 없습니다. 다시 촬영해주세요."
    
    # 텍스트 분리
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        return "텍스트를 인식할 수 없습니다. 다시 촬영해주세요."
        
    main_category = parts[0]
    components = parts[1:] if len(parts) > 1 else []

    print(f"📂 메인 카테고리: '{main_category}'")
    print(f"🧩 구성요소들: {components}")

    # 카테고리 확인 및 기본 가이드 생성
    category_id = classify_category(main_category)
    if not category_id:
        return "사진을 인식할 수 없습니다 :( 다시 촬영해주세요."

    guide = recycle_guide[category_id]
    print(f"📋 기본 가이드: {guide}")

    # 구성 요소별 가이드 추가
    for component in components:
        matched_ids = classify_com_pack(component)
        matched_ids = list(set(matched_ids))  # 중복 제거

        for pack_id in matched_ids:
            if pack_id in com_pack_guide:
                if pack_id == 5:  # "뚜껑"의 경우
                    words = component.split()
                    material = None
                    for word in words:
                        if word in material_mapping:
                            material = material_mapping[word]
                            break
                    if material:
                        additional_guide = com_pack_guide[pack_id].format(material)
                    else:
                        additional_guide = "뚜껑은 분리하여 재질에 맞게 배출해주세요."
                else:
                    additional_guide = com_pack_guide[pack_id]

                guide += f" {additional_guide}"
                print(f"➕ 추가 가이드: {additional_guide}")

    return guide

def correct_orientation(img):
    """이미지 방향 보정"""
    try:
        for orientation in ExifTags.TAGS.keys():
            if ExifTags.TAGS[orientation] == 'Orientation':
                break
        exif = img._getexif()
        if exif is not None:
            orientation_value = exif.get(orientation, None)
            if orientation_value == 3:
                img = img.rotate(180, expand=True)
            elif orientation_value == 6:
                img = img.rotate(270, expand=True)
            elif orientation_value == 8:
                img = img.rotate(90, expand=True)
    except (AttributeError, KeyError, IndexError, TypeError):
        pass
    return img

def safe_crop_image(img, x1, y1, x2, y2):
    """안전한 이미지 크롭"""
    width, height = img.size
    x1 = max(0, min(int(x1), width))
    y1 = max(0, min(int(y1), height))
    x2 = max(x1, min(int(x2), width))
    y2 = max(y1, min(int(y2), height))
    
    if x2 - x1 < 10 or y2 - y1 < 10:  # 너무 작은 영역은 무시
        return None
        
    return img.crop((x1, y1, x2, y2))

async def extract_and_display_text(image_path, conf_thresh=0.5):
    """메인 OCR + YOLO 탐지 함수"""
    print(f"🔍 이미지 분석 시작: {image_path}")
    
    if model is None:
        return "YOLO 모델이 로드되지 않았습니다. 서버를 다시 시작해주세요."
    
    if ocr is None:
        return "OCR 모델이 로드되지 않았습니다. 서버를 다시 시작해주세요."

    class_texts = {0: [], 1: []}

    try:
        img = Image.open(image_path)
        img = correct_orientation(img)
        print(f"📷 이미지 크기: {img.size}")
        
        # 이미지가 너무 작은 경우 처리
        if img.size[0] < 100 or img.size[1] < 100:
            return "이미지가 너무 작습니다. 더 큰 이미지로 다시 시도해주세요."
            
    except Exception as e:
        print(f"❌ 이미지 로드 오류: {e}")
        return "이미지를 읽을 수 없습니다. 다른 이미지로 시도해주세요."

    try:
        # YOLO 탐지
        print("🤖 YOLO 객체 탐지 실행 중...")
        results = model(image_path)
        detections = results.xyxy[0].cpu().numpy()
        
        print(f"🎯 탐지된 객체 수: {detections.shape[0]}")

        if detections.shape[0] == 0:
            return "탐지된 객체가 없습니다. 재활용품이 명확하게 보이도록 다시 촬영해주세요."

        # 각 탐지된 객체에 대해 OCR 수행
        for i, detection in enumerate(detections):
            try:
                x1, y1, x2, y2, conf, cls = detection
                print(f"📦 객체 {i+1}: 신뢰도 {conf:.3f}, 클래스 {int(cls)}, 박스 ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
                
                if conf >= conf_thresh:
                    cls = int(cls)
                    cropped_img = safe_crop_image(img, x1, y1, x2, y2)
                    
                    if cropped_img is None:
                        print(f"   - 크롭된 이미지가 너무 작아 무시됨")
                        continue
                        
                    cropped_cv2 = cv2.cvtColor(np.array(cropped_img), cv2.COLOR_RGB2BGR)
                    
                    # 디버깅용 이미지 저장 (선택적)
                    debug_path = f"debug_cropped_{i}.jpg"
                    cv2.imwrite(debug_path, cropped_cv2)
                    print(f"💾 잘린 이미지 저장: {debug_path}")
                    
                    # OCR 수행
                    print(f"🔤 OCR 수행 중...")
                    result = ocr.ocr(cropped_cv2, cls=True)

                    if result and result[0]:
                        print(f"📝 OCR 결과:")
                        for line in result[0]:
                            if line and len(line) >= 2 and line[1]:
                                detected_text = line[1][0]
                                confidence = line[1][1]
                                print(f"   - '{detected_text}' (신뢰도: {confidence:.3f})")
                                if confidence > 0.5:  # OCR 신뢰도 필터링
                                    class_texts[cls].append(detected_text)
                    else:
                        print("   - OCR에서 텍스트를 찾지 못함")
                        
                    # 디버그 파일 정리
                    try:
                        if os.path.exists(debug_path):
                            os.remove(debug_path)
                    except:
                        pass
                        
                else:
                    print(f"   - 신뢰도가 낮아 무시됨 (임계값: {conf_thresh})")
                    
            except Exception as e:
                print(f"❌ 객체 {i+1} 처리 중 오류: {e}")
                continue

    except Exception as e:
        print(f"❌ YOLO 탐지 중 오류: {e}")
        return "객체 탐지 중 오류가 발생했습니다."

    # 텍스트 정규화
    try:
        normalized_class_texts = {}
        for cls, texts in class_texts.items():
            if texts:
                print(f"🏷️ 클래스 {cls} 원본 텍스트: {texts}")
                normalized_texts = [normalize_text_with_priority(text, normalization_table) for text in texts if text.strip()]
                if normalized_texts:
                    normalized_class_texts[cls] = " ".join(normalized_texts)
                    print(f"🏷️ 클래스 {cls} 정규화된 텍스트: {normalized_class_texts[cls]}")

        final_text = ", ".join([text for text in normalized_class_texts.values() if text and text.strip()])
        print(f"🎯 최종 인식된 텍스트: '{final_text}'")
        
        if final_text:
            guide = generate_guide(final_text)
            print(f"📋 생성된 가이드: {guide}")
            return guide
        else:
            return "텍스트를 인식할 수 없습니다. 라벨이 명확하게 보이도록 다시 촬영해주세요."
            
    except Exception as e:
        print(f"❌ 텍스트 처리 중 오류: {e}")
        return "텍스트 처리 중 오류가 발생했습니다."

@app.get("/")
async def root():
    """헬스 체크 엔드포인트"""
    return {"message": "재활용 가이드 API 서버가 실행 중입니다."}

@app.get("/health")
async def health_check():
    """상세 헬스 체크"""
    return {
        "status": "healthy",
        "yolo_model": "loaded" if model is not None else "not_loaded",
        "ocr_model": "loaded" if ocr is not None else "not_loaded"
    }

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """이미지 업로드 및 재활용 가이드 예측"""
    print("🔥🔥🔥 PREDICT 엔드포인트 호출됨!!! 🔥🔥🔥")
    print("=" * 50, flush=True)
    print("🚀 새로운 예측 요청 받음", flush=True)
    print(f"📋 파일명: {file.filename}", flush=True)
    print(f"📋 컨텐츠 타입: {file.content_type}", flush=True)
    
    # 파일 검증
    if not file.filename:
        print("❌ 파일명이 없음", flush=True)
        raise HTTPException(status_code=400, detail="파일이 선택되지 않았습니다.")
    
    # 지원하는 이미지 형식 확인
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    file_extension = os.path.splitext(file.filename.lower())[1]
    if file_extension not in allowed_extensions:
        raise HTTPException(status_code=400, detail="지원하지 않는 파일 형식입니다. JPG, PNG, BMP, TIFF 파일만 업로드 가능합니다.")
    
    # 파일 크기 검증 (10MB 제한)
    file_size = 0
    temp_filename = f"temp_{uuid.uuid4()}{file_extension}"
    
    try:
        # 파일 저장
        with open(temp_filename, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):  # 1MB씩 읽기
                file_size += len(chunk)
                if file_size > 10 * 1024 * 1024:  # 10MB 제한
                    raise HTTPException(status_code=413, detail="파일 크기가 10MB를 초과합니다.")
                buffer.write(chunk)
        
        print(f"📁 파일 저장 완료: {temp_filename}")
        print(f"📏 파일 크기: {file_size} bytes")

        # 이미지 유효성 검증
        try:
            img = Image.open(temp_filename)
            img.verify()  # 이미지 무결성 검증
            print(f"🖼️ 이미지 검증 완료")
        except Exception as e:
            raise HTTPException(status_code=400, detail="유효하지 않은 이미지 파일입니다.")

        # 이미지 분석 실행
        guide_text = await extract_and_display_text(temp_filename)
        print(f"✅ 최종 응답: {guide_text}")
        print("=" * 50)
        
        return JSONResponse(content={
            "guide": guide_text,
            "status": "success"
        })
        
    except HTTPException as he:
        print(f"❌ HTTP 예외 발생: {he.detail}", flush=True)
        raise
    except Exception as e:
        print(f"❌ 일반 예외 발생: {e}", flush=True)
        return JSONResponse(
            status_code=500,
            content={
                "guide": "서버에서 처리 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요.",
                "status": "error",
                "error": str(e)
            }
        )
    finally:
        # 임시 파일 정리
        try:
            if os.path.exists(temp_filename):
                os.remove(temp_filename)
                print(f"🗑️ 임시 파일 삭제: {temp_filename}")
        except Exception as e:
            print(f"⚠️ 임시 파일 삭제 실패: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
