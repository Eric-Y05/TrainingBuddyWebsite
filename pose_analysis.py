import cv2
import mediapipe as mp
import numpy as np
import math
from collections import defaultdict

# 初始化 MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1, min_detection_confidence=0.5)


def calculate_angle(a, b, c):
    """计算三个点间的角度"""
    a = np.array(a)  # 第一点
    b = np.array(b)  # 中点
    c = np.array(c)  # 第三点
    radians = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle


def process_video(video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # 获取 FPS，默认为 30
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

    angles_data = []  # 存储每帧角度和时间
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        current_time = frame_count / fps  # 时间戳（秒）
        frame_count += 1

        # 转换为 RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            # 获取关键点坐标（示例：左肘角度 - 肩膀-肘-手腕）
            shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                     landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                     landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            elbow_angle = calculate_angle(shoulder, elbow, wrist)

            # 膝关节角度（髋-膝-踝）
            hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                    landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
            ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                     landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
            knee_angle = calculate_angle(hip, knee, ankle)

            angles_data.append({'elbow': elbow_angle, 'knee': knee_angle, 'time': current_time})

            # 绘制关键点和连接线（人体结构示意图）
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            # 标注角度
            cv2.putText(frame, str(int(elbow_angle)),
                        tuple(np.multiply(elbow, [frame_width, frame_height]).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, str(int(knee_angle)), tuple(np.multiply(knee, [frame_width, frame_height]).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

        out.write(frame)

    cap.release()
    out.release()
    return angles_data  # 返回带时间的角度数据


EXERCISE_RULES = {
    'squat': {
        'target_muscles': ['股四头肌', '臀大肌', '腓肠肌'],
        'ideal_knee_angle': (70, 120),  # 度，理想范围
        'risks': {
            'knee_too_deep': {'condition': lambda angle: angle < 70, 'risk': '膝关节过度弯曲，可能导致膝盖损伤',
                              'advice': '保持膝盖角度大于70度，避免膝盖超过脚趾。'}
        }
    },
    # 添加更多动作，如 'pushup': {...}
}


def merge_time_ranges(times, tolerance=0.1):
    """合并连续时间为范围"""
    if not times:
        return []
    times.sort()
    ranges = []
    start = times[0]
    prev = times[0]
    for t in times[1:]:
        if t - prev <= (1 / 30) + tolerance:  # 假设帧间隔，允许小误差
            prev = t
        else:
            ranges.append(f"{start:.1f}s - {prev:.1f}s")
            start = t
            prev = t
    ranges.append(f"{start:.1f}s - {prev:.1f}s")
    return ranges


def analyze_angles(angles_data, exercise='squat'):
    rules = EXERCISE_RULES.get(exercise, {})
    risk_times = defaultdict(list)  # 风险键 -> 时间列表

    effective = any(rules['ideal_knee_angle'][0] < a['knee'] < rules['ideal_knee_angle'][1] for a in angles_data)

    for angles in angles_data:
        knee = angles.get('knee', 0)
        time = angles.get('time', 0)
        for risk_key, risk in rules['risks'].items():
            if risk['condition'](knee):
                risk_times[risk_key].append(time)

    feedback = []
    for risk_key, times in risk_times.items():
        risk = rules['risks'][risk_key]
        time_ranges = merge_time_ranges(times)
        time_str = " 和 ".join(time_ranges) if time_ranges else ""
        feedback.append({
            'risk': risk['risk'],
            'advice': risk['advice'],
            'times': time_str
        })

    muscles = rules['target_muscles']
    overall = f"目标肌群: {', '.join(muscles)}. 是否有效锻炼: {'是' if effective else '否'}."
    return {'feedback': feedback, 'overall': overall}