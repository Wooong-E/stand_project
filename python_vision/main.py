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

# --- Initialize MediaPipe ---
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_face_det = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8, min_tracking_confidence=0.5)
face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)
face_detection = mp_face_det.FaceDetection(model_selection=0, min_detection_confidence=0.5)

current_mode = MODE_AUTO
target_pan = 0
target_height = 0
status_msg = "초기화 중..."

last_face_x = 0.5
last_face_y = 0.5

try:
    font = ImageFont.truetype("malgun.ttf", 20)
except:
    font = ImageFont.load_default()

def put_korean_text(img, text, pos, color=(255, 255, 255)):
    img_pil = Image.fromarray(img)
    draw = ImageDraw.Draw(img_pil)
    draw.text(pos, text, font=font, fill=color)
    return np.array(img_pil)

ser = None
if USE_SERIAL:
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
        time.sleep(2)
    except Exception as e:
        print(f"Serial Error: {e}")

def send_command(cmd_type, value):
    if USE_SERIAL and ser:
        msg = f"<{cmd_type},{int(value)}>"
        ser.write(msg.encode())

def get_hand_pose(hand_landmarks, handedness):
    lm = hand_landmarks.landmark
    label = handedness.classification[0].label
    f_up = []
    thumb_ext = np.linalg.norm(np.array([lm[4].x - lm[5].x, lm[4].y - lm[5].y])) > 0.07
    f_up.append(thumb_ext)
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        f_up.append(lm[tip].y < lm[pip].y)
    if label == "Left": is_palm = lm[5].x > lm[17].x
    else: is_palm = lm[5].x < lm[17].x
    vec = np.array([lm[4].x - lm[2].x, lm[4].y - lm[2].y])
    norm = np.linalg.norm(vec)
    if norm > 0: vec /= norm
    t_dir = "NONE"
    if thumb_ext:
        if abs(vec[0]) > 0.7: t_dir = "LEFT" if vec[0] < 0 else "RIGHT"
        elif abs(vec[1]) > 0.7: t_dir = "UP" if vec[1] < 0 else "DOWN"
    return f_up, is_palm, t_dir

def get_face_pitch_normalized(mesh_results):
    if not mesh_results.multi_face_landmarks:
        return None
    landmarks = mesh_results.multi_face_landmarks[0].landmark
    nose_tip = landmarks[1]
    chin = landmarks[152]
    forehead = landmarks[10]
    face_height = chin.y - forehead.y
    if face_height == 0: return 0
    pitch_ratio = (chin.y - nose_tip.y) / face_height
    return pitch_ratio

cap = cv2.VideoCapture(1)
if not cap.isOpened(): cap = cv2.VideoCapture(0)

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
        
        gesture_active = False
        loop_count += 1

        if hand_results.multi_hand_landmarks:
            for hand_lms, handedness in zip(hand_results.multi_hand_landmarks, hand_results.multi_handedness):
                mp_draw.draw_landmarks(image, hand_lms, mp_hands.HAND_CONNECTIONS)
                f_up, is_palm, t_dir = get_hand_pose(hand_lms, handedness)
                
                if f_up[1] and not f_up[2] and not f_up[3] and not f_up[4]: 
                    current_mode = MODE_AUTO
                    status_msg = "자동 모드 전환됨"
                elif f_up[1] and f_up[2] and not f_up[3] and not f_up[4]: 
                    current_mode = MODE_GESTURE
                    status_msg = "제스처 모드 전환됨"
                
                if current_mode == MODE_GESTURE:
                    gesture_active = True
                    if loop_count % 3 == 0:
                        num_up = sum(f_up)
                        if num_up == 0:
                            status_msg = "제스처: 주먹 (정지)"
                            send_command("S", 0); target_height = 0
                        elif f_up[0] and not (f_up[1] or f_up[2]):
                            if t_dir == "LEFT":
                                target_pan = max(-45, target_pan - 1)
                                send_command("R", target_pan)
                                status_msg = "제스처: 엄지 좌 (좌회전)"
                            elif t_dir == "RIGHT":
                                target_pan = min(45, target_pan + 1)
                                send_command("R", target_pan)
                                status_msg = "제스처: 엄지 우 (우회전)"
                            elif t_dir == "UP":
                                status_msg = "제스처: 엄지 상 (상승)"
                                send_command("H", 1)
                            elif t_dir == "DOWN":
                                status_msg = "제스처: 엄지 하 (하강)"
                                send_command("H", -1)
                        else:
                            status_msg = f"제스처: {'손바닥' if is_palm else '손등'} (기울기)"
                            send_command("T", 1 if is_palm else -1)
        
        if current_mode == MODE_GESTURE and not gesture_active:
            status_msg = "제스처: 없음 (정지)"
            send_command("S", 0); target_height = 0

        if current_mode == MODE_AUTO and not gesture_active:
            pitch_ratio = get_face_pitch_normalized(mesh_results)
            
            if face_results.detections:
                detection = face_results.detections[0]
                bbox = detection.location_data.relative_bounding_box
                cx, cy = bbox.xmin + bbox.width / 2, bbox.ymin + bbox.height / 2
                face_size = bbox.width * bbox.height 
                last_face_x, last_face_y = cx, cy
                
                if loop_count % 3 == 0:
                    if cy < 0.25:
                        status_msg = "상태: 위쪽 경계 도달 (상승)"
                        send_command("H", 1)
                    elif cy > 0.75:
                        status_msg = "상태: 아래쪽 경계 도달 (하강)"
                        send_command("H", -1)
                    elif cx < 0.25:
                        status_msg = "상태: 왼쪽 경계 도달 (회전)"
                        target_pan = max(-45, target_pan - 1)
                        send_command("R", target_pan)
                    elif cx > 0.75:
                        status_msg = "상태: 오른쪽 경계 도달 (회전)"
                        target_pan = min(45, target_pan + 1)
                        send_command("R", target_pan)
                    elif pitch_ratio is not None and pitch_ratio > 0.58:
                        status_msg = "상태: 천장 감지 (복귀)"
                        if abs(target_pan) > 1:
                            target_pan *= 0.9
                            send_command("R", target_pan)
                    elif face_size > 0.12:
                        status_msg = "상태: 얼굴 가까움 (뒤로)"
                        send_command("T", 1)
                    elif face_size < 0.015:
                        status_msg = "상태: 얼굴 멂 (앞으로)"
                        send_command("T", -1)
                    else:
                        err_x = cx - 0.5
                        if abs(err_x) > 0.1:
                            target_pan = np.clip(target_pan + (err_x * 2), -45, 45)
                            send_command("R", target_pan)
                            status_msg = "상태: 중앙 정렬 중"
                        else:
                            status_msg = "상태: 양호"
                            send_command("H", 0); send_command("S", 0)
            else:
                if loop_count % 3 == 0:
                    if last_face_y < 0.35: 
                        status_msg = "유실 예측: 위쪽 (상승)"
                        send_command("H", 1)
                    elif last_face_y > 0.65: 
                        status_msg = "유실 예측: 아래쪽 (하강)"
                        send_command("H", -1)
                    elif last_face_x < 0.35:
                        status_msg = "유실 예측: 왼쪽 (회전)"
                        target_pan = max(-45, target_pan - 1)
                        send_command("R", target_pan)
                    elif last_face_x > 0.65:
                        status_msg = "유실 예측: 오른쪽 (회전)"
                        target_pan = min(45, target_pan + 1)
                        send_command("R", target_pan)
                    else:
                        status_msg = "상태: 얼굴 없음 (대기)"
                        send_command("S", 0)

        # UI Overlay
        cv2.rectangle(image, (0, 0), (640, 45), (0, 0, 0), -1)
        image = put_korean_text(image, f"모드: {current_mode}", (10, 10), (0, 255, 0))
        image = put_korean_text(image, f"로그: {status_msg}", (220, 10), (255, 255, 255))
        cv2.imshow("Smart Laptop Stand", image)
        if cv2.waitKey(1) & 0xFF == 27: break
finally:
    if cap: cap.release()
    cv2.destroyAllWindows()
    if ser: ser.close()
