# -*- coding: utf-8 -*-
import cv2
import mediapipe as mp
import serial
import time
import numpy as np
from PIL import ImageFont, ImageDraw, Image

# --- Configuration ---
SERIAL_PORT = "COM5"
BAUD_RATE = 115200
USE_SERIAL = True

MODE_AUTO = "자동 조정 모드"
MODE_GESTURE = "제스처 제어 모드"
MODE_POSTURE = "자세 교정 모드"
MODE_IDLE = "대기 모드"

# --- Initialize MediaPipe ---
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_face_det = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)
face_detection = mp_face_det.FaceDetection(model_selection=0, min_detection_confidence=0.5)

current_mode = MODE_AUTO
target_pan = 0
target_height = 0
status_msg = "준비됨"

pending_mode = None
mode_intent_start_time = 0
MODE_SWITCH_DELAY = 1.0 

last_face_x, last_face_y = 0.5, 0.5
posture_start_time, posture_phase = 0, 0
bad_posture_type = ""

try:
    font = ImageFont.truetype("malgun.ttf", 20)
except:
    font = ImageFont.load_default()

def put_korean_text(img, text, pos, color=(255, 255, 255)):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(img_pil)
    draw.text(pos, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

ser = None
if USE_SERIAL:
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
        time.sleep(2)
    except: pass

def send_command(cmd_type, value):
    if USE_SERIAL and ser:
        msg = f"<{cmd_type},{int(round(value))}>"
        ser.write(msg.encode())

def get_hand_pose(hand_landmarks, handedness):
    lm = hand_landmarks.landmark
    
    if handedness.classification:
        label = handedness.classification[0].label 
    else:
        label = "Right"
    
    hand_size = np.linalg.norm(np.array([lm[0].x - lm[9].x, lm[0].y - lm[9].y]))
    if hand_size < 0.001: hand_size = 0.1
    
    f_up = []
    thumb_vec = np.array([lm[4].x - lm[2].x, lm[4].y - lm[2].y])
    thumb_dist = np.linalg.norm(thumb_vec)
    f_up.append(thumb_dist > hand_size * 0.6)

    for tip, mcp in [(8, 5), (12, 9), (16, 13), (20, 17)]:
        tip_wrist = np.linalg.norm(np.array([lm[tip].x - lm[0].x, lm[tip].y - lm[0].y]))
        mcp_wrist = np.linalg.norm(np.array([lm[mcp].x - lm[0].x, lm[mcp].y - lm[0].y]))
        f_up.append(tip_wrist > mcp_wrist * 1.2)
    
    v1 = np.array([lm[5].x - lm[0].x, lm[5].y - lm[0].y])
    v2 = np.array([lm[17].x - lm[0].x, lm[17].y - lm[0].y])
    cp = v1[0] * v2[1] - v1[1] * v2[0]
    if label == "Left": is_palm = cp < 0
    else: is_palm = cp > 0
    
    ptr_vec = np.array([lm[8].x - lm[5].x, lm[8].y - lm[5].y])
    norm = np.linalg.norm(ptr_vec)
    if norm > 0: ptr_vec /= norm
    
    ptr_dir = "NONE"
    if abs(ptr_vec[0]) > 0.7:
        ptr_dir = "LEFT" if ptr_vec[0] < 0 else "RIGHT"
    elif abs(ptr_vec[1]) > 0.7:
        ptr_dir = "DOWN" if ptr_vec[1] > 0 else "UP"

    is_upright = lm[12].y < lm[9].y - (hand_size * 0.2)

    return f_up, is_palm, ptr_dir, hand_size, is_upright

def get_face_posture_data(mesh_results):
    if not mesh_results.multi_face_landmarks: return None, None
    landmarks = mesh_results.multi_face_landmarks[0].landmark
    nose_tip, chin, forehead = landmarks[1], landmarks[152], landmarks[10]
    left_eye, right_eye = landmarks[33], landmarks[263]
    face_height = abs(chin.y - forehead.y)
    if face_height < 0.001: return 0, 0
    pitch_ratio = (chin.y - nose_tip.y) / face_height
    roll_angle = np.degrees(np.arctan2(right_eye.y - left_eye.y, right_eye.x - left_eye.x))
    return pitch_ratio, abs(roll_angle)
def select_camera():
    print("\n" + "="*30)
    print(" [카메라 선택 모드]")
    print("="*30)

    available_indices = []
    # 최대 3개의 카메라 인덱스까지 확인
    for i in range(3):
        temp_cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if temp_cap.isOpened():
            ret, _ = temp_cap.read()
            if ret:
                available_indices.append(i)
            temp_cap.release()

    if not available_indices:
        print("연결된 카메라를 찾을 수 없습니다. 기본값(0)으로 시도합니다.")
        return 0

    for idx in available_indices:
        desc = "내장 카메라" if idx == 0 else f"외부 웹캠 (Index {idx})"
        print(f" [{idx}] {desc}")

    while True:
        try:
            choice = input(f"\n사용할 카메라 번호를 선택하세요 ({'/'.join(map(str, available_indices))}): ").strip()
            if not choice: # 엔터만 치면 첫 번째 카메라 선택
                return available_indices[0]
            choice = int(choice)
            if choice in available_indices:
                return choice
            else:
                print("목록에 있는 번호를 입력해주세요.")
        except ValueError:
            print("숫자를 입력해주세요.")

camera_idx = select_camera()
cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)

loop_count = 0

try:
    while cap.isOpened():
        success, image = cap.read()
        if not success: break
        image = cv2.flip(image, 1)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        hand_results = hands.process(rgb_image)
        face_results = face_detection.process(rgb_image)
        mesh_results = face_mesh.process(rgb_image)
        
        gesture_detected = False
        loop_count += 1

        if hand_results.multi_hand_landmarks:
            gesture_detected = True
            for hand_lms, handedness in zip(hand_results.multi_hand_landmarks, hand_results.multi_handedness):
                mp_draw.draw_landmarks(image, hand_lms, mp_hands.HAND_CONNECTIONS)
                f_up, is_palm, ptr_dir, hand_size, upright = get_hand_pose(hand_lms, handedness)
                
                num_up = sum(f_up)
                num_no_thumb = sum(f_up[1:])
                
                detected_intent = None
                if num_up == 0: detected_intent = MODE_IDLE
                elif not f_up[0]:
                    if num_no_thumb == 1: detected_intent = MODE_AUTO
                    elif num_no_thumb == 2: detected_intent = MODE_GESTURE
                    elif num_no_thumb == 3: detected_intent = MODE_POSTURE
                
                if detected_intent and detected_intent != current_mode:
                    if pending_mode == detected_intent:
                        if time.time() - mode_intent_start_time > MODE_SWITCH_DELAY:
                            current_mode = detected_intent
                            pending_mode = None
                            if current_mode == MODE_GESTURE:
                                target_pan = 0
                            elif current_mode == MODE_POSTURE:
                                posture_phase = 1
                                posture_start_time = time.time()
                            elif current_mode == MODE_IDLE:
                                send_command("S", 0)
                            status_msg = f"{current_mode} 전환됨"
                    else:
                        pending_mode = detected_intent
                        mode_intent_start_time = time.time()
                else: pending_mode = None

                if current_mode == MODE_GESTURE:
                    if loop_count % 2 == 0:
                        if f_up[1] and f_up[2] and not (f_up[0] or f_up[3] or f_up[4]):
                            if ptr_dir == "LEFT":
                                target_pan = max(-45, target_pan - 1)
                                send_command("R", target_pan)
                                status_msg = "제스처: 검지중지 좌 (좌회전)"
                            elif ptr_dir == "RIGHT":
                                target_pan = min(45, target_pan + 1)
                                send_command("R", target_pan)
                                status_msg = "제스처: 검지중지 우 (우회전)"
                        
                        elif f_up[0] and num_no_thumb == 0:
                            ############################################################
                            #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
                            #!!!!!!!!!!!!!!!!!  FIXED THUMB GESTURE LOGIC  !!!!!!!!!!!!!!!!!!!!
                            #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
                            # 기존: ptr_dir 기반 (잘못된 로직)
                            # 수정: thumb_vec 기반으로 위/아래 정확히 판정
                            thumb_vec = np.array([hand_lms.landmark[4].x - hand_lms.landmark[2].x,
                                                  hand_lms.landmark[4].y - hand_lms.landmark[2].y])

                            # y축은 화면 기준: 위로 가면 값이 감소
                            if abs(thumb_vec[1]) > abs(thumb_vec[0]):
                                if thumb_vec[1] < 0:
                                    send_command("H", 1)
                                    status_msg = "제스처: 엄지 상"
                                else:
                                    send_command("H", -1)
                                    status_msg = "제스처: 엄지 하"
                            ############################################################
                            #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
                            #!!!!!!!!!!!!!!!!!  FIXED THUMB GESTURE LOGIC  !!!!!!!!!!!!!!!!!!!!
                            #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

                        
                        elif num_no_thumb >= 3 and upright:
                            if is_palm:
                                send_command("T", 1)
                                status_msg = "제스처: 손바닥 (기울기 뒤)"
                            else:
                                send_command("T", -1)
                                status_msg = "제스처: 손등 (기울기 앞)"

        if current_mode == MODE_IDLE:
            status_msg = "대기 모드: 정지 중"
        elif current_mode == MODE_POSTURE:
            elapsed = time.time() - posture_start_time
            pitch, roll = get_face_posture_data(mesh_results)
            if posture_phase == 1:
                countdown = 3 - int(elapsed)
                status_msg = f"자세 교정: 바른 자세 유지하세요! ({max(0, countdown)})"
                if elapsed > 3.0:
                    posture_phase = 2
                    status_msg = "자세 교정: 감시 중"
            elif posture_phase == 2:
                status_msg = "자세 교정: 분석 중..."
                if pitch is not None:
                    bad = False
                    if pitch < 0.38 or pitch > 0.62:
                        bad = True
                        bad_posture_type = "목 각도"
                    elif roll > 20:
                        bad = True
                        bad_posture_type = "기울어짐"
                    if bad:
                        posture_phase = 3
                        posture_start_time = time.time()
            elif posture_phase == 3:
                status_msg = f"불안정한 자세 감지!! ({bad_posture_type})"
                send_command("H", 1)
                if elapsed > 1.5:
                    posture_phase = 4
                    posture_start_time = time.time()
            elif posture_phase == 4:
                status_msg = "3초 동안 바른 자세로 돌아오세요!"
                send_command("H", 0)
                if elapsed > 3.0:
                    posture_phase = 5
                    posture_start_time = time.time()
            elif posture_phase == 5:
                status_msg = "자세 복귀 중..."
                send_command("H", -1)
                if elapsed > 1.5:
                    send_command("H", 0)
                    posture_phase = 1
                    posture_start_time = time.time()

        elif current_mode == MODE_AUTO:
            if not gesture_detected and loop_count % 3 == 0:
                pitch, _ = get_face_posture_data(mesh_results)
                if face_results.detections:
                    bbox = face_results.detections[0].location_data.relative_bounding_box
                    cx, cy, face_sz = bbox.xmin + bbox.width/2, bbox.ymin + bbox.height/2, bbox.width * bbox.height
                    last_face_x, last_face_y = cx, cy
                    if pitch is not None and pitch > 0.60:
                        status_msg = "상태: 천장 감지"
                        if abs(target_pan) > 1:
                            target_pan *= 0.9
                            send_command("R", target_pan)
                    elif cy < 0.25:
                        send_command("H", 1)
                        status_msg = "상태: 위쪽 추적"
                    elif cy > 0.75:
                        send_command("H", -1)
                        status_msg = "상태: 아래쪽 추적"
                    elif cx < 0.25:
                        target_pan = max(-45, target_pan - 1)
                        send_command("R", target_pan)
                        status_msg = "상태: 왼쪽 추적"
                    elif cx > 0.75:
                        target_pan = min(45, target_pan + 1)
                        send_command("R", target_pan)
                        status_msg = "상태: 오른쪽 추적"
                    elif face_sz > 0.12:
                        send_command("T", 1)
                        status_msg = "상태: 가까움"
                    else:
                        err_x = cx - 0.5
                        if abs(err_x) > 0.12:
                            target_pan = np.clip(target_pan + (err_x * 4), -45, 45)
                            send_command("R", target_pan)
                            status_msg = "상태: 중앙 정렬"
                        else:
                            status_msg = "상태: 정상"
                            send_command("H", 0)
                            send_command("S", 0)
                else:
                    if last_face_y < 0.35:
                        send_command("H", 1)
                        status_msg = "유실: 위"
                    elif last_face_y > 0.65:
                        send_command("H", -1)
                        status_msg = "유실: 아래"
                    elif last_face_x < 0.35:
                        target_pan = max(-45, target_pan - 1)
                        send_command("R", target_pan)
                        status_msg = "유실: 왼"
                    elif last_face_x > 0.65:
                        target_pan = min(45, target_pan + 1)
                        send_command("R", target_pan)
                        status_msg = "유실: 오"
                    else:
                        status_msg = "상태: 얼굴 없음"
                        send_command("S", 0)

        if current_mode == MODE_GESTURE and not gesture_detected:
            status_msg = "제스처: 없음"
            send_command("S", 0)
            target_height = 0

        cv2.rectangle(image, (0, 0), (640, 45), (0, 0, 0), -1)
        if pending_mode:
            progress = int((time.time() - mode_intent_start_time) / MODE_SWITCH_DELAY * 640)
            cv2.rectangle(image, (0, 40), (progress, 45), (0, 255, 255), -1)
        
        image = put_korean_text(image, f"모드: {current_mode}", (10, 10), (0, 255, 0))
        image = put_korean_text(image, f"로그: {status_msg}", (220, 10), (255, 255, 255))
        
        cv2.imshow("Smart Laptop Stand", image)
        if cv2.waitKey(1) & 0xFF == 27: break
finally:
    if cap: cap.release()
    cv2.destroyAllWindows()
    if ser: ser.close()