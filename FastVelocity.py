import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import csv
import re
from collections import Counter
from scipy.optimize import linear_sum_assignment
from SleepMonitor import process_sleep_monitor

def read_csv_to_vectors(file_path):
    """读取CSV文件，将每行数据转换为向量并存储在列表中"""
    row_vectors = []
    with open(file_path, 'r') as file:
        for line in file:
            row = re.split(r'[,\s]+', line.strip())
            row = [x.strip('"') for x in row]
            try:
                row = [float(x) for x in row if x]
            except ValueError:
                continue
            row_vectors.append(row)
    return row_vectors

class KalmanTracker:
    """卡尔曼滤波追踪器"""
    def __init__(self, initial_position, coordinate_bounds=None):
        self.kalman = cv2.KalmanFilter(4, 2)  # 4个状态变量(x,y,vx,vy), 2个测量值(x,y)
        self.kalman.measurementMatrix = np.array([[1, 0, 0, 0],
                                                 [0, 1, 0, 0]], np.float32)
        self.kalman.transitionMatrix = np.array([[1, 0, 1, 0],
                                               [0, 1, 0, 1],
                                               [0, 0, 1, 0],
                                               [0, 0, 0, 1]], np.float32)
        self.kalman.processNoiseCov = 0.01 * np.eye(4, dtype=np.float32)  # 减小过程噪声，使轨迹更加平滑且具有惯性(原0.03)
        self.kalman.measurementNoiseCov = 5 * np.eye(2, dtype=np.float32)
        self.kalman.errorCovPost = np.eye(4, dtype=np.float32)
        
        # 坐标边界限制
        self.coordinate_bounds = coordinate_bounds
        
        # 初始化状态
        self.kalman.statePre = np.array([initial_position[0], initial_position[1], 0, 0], np.float32)
        self.kalman.statePost = np.array([initial_position[0], initial_position[1], 0, 0], np.float32)
        
        self.lost_count = 0
        self.max_lost_frames = 50  # 修改为50帧
        
    def predict(self):
        """预测下一帧位置"""
        prediction = self.kalman.predict()
        
        # 如果有边界限制，约束预测位置
        if self.coordinate_bounds:
            min_x, max_x, min_y, max_y = self.coordinate_bounds
            prediction[0] = np.clip(prediction[0], min_x, max_x)
            prediction[1] = np.clip(prediction[1], min_y, max_y)
            
        return prediction
    
    def update(self, measurement):
        """更新卡尔曼滤波器"""
        # 如果有边界限制，约束测量值
        if self.coordinate_bounds:
            min_x, max_x, min_y, max_y = self.coordinate_bounds
            measurement[0] = np.clip(measurement[0], min_x, max_x)
            measurement[1] = np.clip(measurement[1], min_y, max_y)
            
        self.kalman.correct(measurement)
        self.lost_count = 0
        
    def get_position(self):
        """获取当前位置"""
        pos = (self.kalman.statePost[0], self.kalman.statePost[1])
        
        # 如果有边界限制，约束当前位置
        if self.coordinate_bounds:
            min_x, max_x, min_y, max_y = self.coordinate_bounds
            pos = (np.clip(pos[0], min_x, max_x), np.clip(pos[1], min_y, max_y))
            
        return pos
    
    def is_lost(self):
        """判断是否丢失追踪"""
        return self.lost_count > self.max_lost_frames
    
    def increment_lost(self):
        """增加丢失帧数"""
        self.lost_count += 1


def parse_coordinates(row_vectors):
    """解析坐标数据，将每行数据转换为坐标对列表"""
    coordinate_frames = []
    coordinate_counts = []
    all_x_coords = []
    all_y_coords = []
    
    for row in row_vectors:
        if len(row) % 2 != 0:
            # 如果元素个数不是偶数，跳过这一行
            continue
        
        # 将数据转换为坐标对
        coordinates = []
        for i in range(0, len(row), 2):
            x, y = row[i], row[i+1]
            coordinates.append((x, y))
            all_x_coords.append(x)
            all_y_coords.append(y)
        
        coordinate_frames.append(coordinates)
        coordinate_counts.append(len(coordinates))
    
    # 计算坐标边界
    if all_x_coords and all_y_coords:
        max_x = max(all_x_coords) + 10
        max_y = max(all_y_coords) + 10
        min_x = max(0, min(all_x_coords) - 10)  # 最小值不能小于0
        min_y = max(0, min(all_y_coords) - 10)
        print(f"坐标边界: X范围[{min_x:.1f}, {max_x:.1f}], Y范围[{min_y:.1f}, {max_y:.1f}]")
        coordinate_bounds = (min_x, max_x, min_y, max_y)
    else:
        coordinate_bounds = None
    
    return coordinate_frames, coordinate_counts, coordinate_bounds


def calculate_target_count(coordinate_counts):
    """计算目标数量，若最大值出现次数>总帧数的1/10则用最大值，否则用众数"""
    if not coordinate_counts:
        return 0
    
    # 使用Counter计算频次
    count_counter = Counter(coordinate_counts)
    total_frames = len(coordinate_counts)
    threshold = total_frames / 30
    
    # 获取最大值及其出现次数
    max_value = max(coordinate_counts)
    max_value_frequency = count_counter[max_value]
    
    # 获取众数及其出现次数
    most_common = count_counter.most_common(1)
    mode_value = most_common[0][0] if most_common else 0
    mode_frequency = most_common[0][1] if most_common else 0
    
    # 判断使用最大值还是众数
    if max_value_frequency > threshold:
        target_count = max_value
        print(f"使用最大值: {target_count}, 出现频率: {max_value_frequency}/{total_frames} ({max_value_frequency/total_frames*100:.1f}%) > 阈值({threshold:.1f})")
    else:
        target_count = mode_value
        print(f"使用众数: {target_count}, 出现频率: {mode_frequency}/{total_frames} ({mode_frequency/total_frames*100:.1f}%)")
        print(f"最大值 {max_value} 出现频率: {max_value_frequency}/{total_frames} ({max_value_frequency/total_frames*100:.1f}%) <= 阈值({threshold:.1f})")
    
    return target_count


def calculate_distance_matrix(trackers, detections):
    """计算追踪器和检测点之间的距离矩阵"""
    if not trackers or not detections:
        return np.array([])
    
    distance_matrix = np.zeros((len(trackers), len(detections)))
    
    for i, tracker in enumerate(trackers):
        tracker_pos = tracker.get_position()
        for j, detection in enumerate(detections):
            distance = np.sqrt((tracker_pos[0] - detection[0])**2 + (tracker_pos[1] - detection[1])**2)
            distance_matrix[i, j] = distance
    
    return distance_matrix


def kalman_tracking(coordinate_frames, target_count):
    """
    使用卡尔曼滤波进行多目标追踪（改进版v3）
    改进点：
    1. 引入门限 (Gating): 在匹配矩阵中直接过滤过远的点
    2. 多阶段匹配 (Cascade): 优先匹配活跃目标，再匹配丢失目标
    3. 动态方向权重: 当目标距离较近（拥挤/交叉）时，大幅增加方向惩罚权重
    4. 减少对单纯欧氏距离的依赖，增强抗遮挡/交叉能力
    """
    if not coordinate_frames or target_count <= 0:
        return []
    
    # 结果列表
    tracking_results = []
    
    # 初始化追踪器列表
    trackers = [None] * target_count
    initialized = False
    
    # 坐标边界
    coordinate_bounds = None
    
    # 参数设置
    max_gating_distance = 200.0  # 门限距离，超过此距离直接视为无穷大代价
    gating_cost_value = 1e6      # 门限代价
    
    proximity_threshold = 100.0  # 定义"拥挤"的距离阈值
    
    print(f"开始Kalman追踪(v3)，目标数量: {target_count}")

    for frame_idx, detections in enumerate(coordinate_frames):
        frame_result = [None] * target_count
        
        # === 1. 初始化阶段 ===
        if not initialized:
            if len(detections) >= target_count:
                sorted_detections = sorted(detections, key=lambda p: p[0])
                for i in range(target_count):
                    kt = KalmanTracker(sorted_detections[i], coordinate_bounds)
                    # 调整Kalman参数
                    kt.kalman.processNoiseCov = 0.01 * np.eye(4, dtype=np.float32)
                    kt.kalman.measurementNoiseCov = 5 * np.eye(2, dtype=np.float32)
                    kt.id = i
                    trackers[i] = kt
                    frame_result[i] = sorted_detections[i]
                
                initialized = True
                print(f"在第 {frame_idx} 帧初始化了 {target_count} 个追踪器")
                
                if tracking_results:
                    print(f"回填处理：前 {len(tracking_results)} 帧使用第 {frame_idx} 帧的坐标补齐")
                    backfill_coords = list(sorted_detections[:target_count])
                    for prev_idx in range(len(tracking_results)):
                        tracking_results[prev_idx] = list(backfill_coords)
            else:
                pass
        
        # === 2. 追踪阶段 ===
        else:
            # --- A. 预测与状态分析 ---
            predict_positions = []
            tracker_predicted_status = [] # (predicted_pos, velocity_vector, is_lost)
            
            for i in range(target_count):
                tracker = trackers[i]
                if tracker.lost_count < 3:
                     prediction = tracker.predict()
                     pos = (float(prediction[0]), float(prediction[1]))
                else:
                    # 停止预测，冻结位置
                    pos = tracker.get_position()
                
                # 记录状态
                v_x = float(tracker.kalman.statePost[2])
                v_y = float(tracker.kalman.statePost[3])
                predict_positions.append(pos)
                tracker_predicted_status.append({'pos': pos, 'v': (v_x, v_y), 'lost': tracker.lost_count})

            # --- B. 拥挤检测 (Proximity Check) ---
            # 检查目标之间是否靠得很近，如果是，增加对运动方向的依赖
            is_crowded = [False] * target_count
            for i in range(target_count):
                for j in range(i + 1, target_count):
                    p1 = predict_positions[i]
                    p2 = predict_positions[j]
                    dist = np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
                    if dist < proximity_threshold:
                        is_crowded[i] = True
                        is_crowded[j] = True

            # --- C. 多阶段匹配 (Cascade Matching) ---
            matched_pairs = {} # tracker_id -> detection_index
            unmatched_detections = set(range(len(detections))) if detections else set()
            
            if detections:
                # 分组：活跃目标优先
                active_trackers_indices = [i for i in range(target_count) if trackers[i].lost_count == 0]
                lost_trackers_indices = [i for i in range(target_count) if trackers[i].lost_count > 0]
                
                # 定义匹配函数
                def run_matching(tracker_indices, available_detection_indices):
                    if not tracker_indices or not available_detection_indices:
                        return
                    
                    det_list = list(available_detection_indices)
                    cost_matrix = np.zeros((len(tracker_indices), len(det_list)))
                    
                    for r, t_idx in enumerate(tracker_indices):
                        tracker = trackers[t_idx]
                        t_pos = predict_positions[t_idx]
                        
                        # 速度信息
                        v_x, v_y = tracker_predicted_status[t_idx]['v']
                        speed = np.sqrt(v_x**2 + v_y**2)
                        last_pos = tracker.get_position() # statePost
                        
                        # 动态权重配置
                        is_tracker_crowded = is_crowded[t_idx]
                        if is_tracker_crowded:
                             # 拥挤/交叉时：
                             # lower speed threshold to enable constraints even if slow
                             direction_weight = 20.0 
                             velocity_diff_weight = 2.0  # 新增：速度大小一致性权重
                             use_motion_constraints = (speed > 0.2) 
                        else:
                             # 平时：
                             direction_weight = 5.0
                             velocity_diff_weight = 0.5
                             use_motion_constraints = (speed > 1.5)
                        
                        for c, d_idx in enumerate(det_list):
                            d_pos = detections[d_idx]
                            
                            # 1. 欧氏距离 (基于预测位置)
                            dist = np.sqrt((t_pos[0]-d_pos[0])**2 + (t_pos[1]-d_pos[1])**2)
                            
                            # 门限过滤
                            if dist > max_gating_distance:
                                cost_matrix[r, c] = gating_cost_value
                                continue
                            
                            cost = dist
                            
                            # 运动一致性约束 (方向 + 速度大小)
                            dx = d_pos[0] - last_pos[0]
                            dy = d_pos[1] - last_pos[1]
                            d_len = np.sqrt(dx**2 + dy**2)
                            
                            if use_motion_constraints and d_len > 0:
                                # 2. 方向一致性 (Cosine)
                                cos_sim = (v_x * dx + v_y * dy) / (speed * d_len)
                                # 惩罚方向不一致
                                cost += direction_weight * (1.0 - cos_sim)
                                
                                # 3. 速度大小一致性 (Magnitude)
                                # 预测应该是继续保持当前速度，所以位移长度 d_len 应该接近 speed
                                vel_diff = abs(d_len - speed)
                                cost += velocity_diff_weight * vel_diff

                            cost_matrix[r, c] = cost
                    
                    # 匈牙利算法
                    row_ind, col_ind = linear_sum_assignment(cost_matrix)
                    
                    for r, c in zip(row_ind, col_ind):
                        if cost_matrix[r, c] < gating_cost_value: # 只接受门限内的匹配
                            t_id = tracker_indices[r]
                            d_id = det_list[c]
                            matched_pairs[t_id] = d_id
                            if d_id in unmatched_detections:
                                unmatched_detections.remove(d_id)

                # 第一阶段：活跃目标
                run_matching(active_trackers_indices, unmatched_detections)
                
                # 第二阶段：丢失目标 (尝试从剩余检测点中找回)
                run_matching(lost_trackers_indices, unmatched_detections)
            
            # --- D. 更新状态 ---
            for t_id in range(target_count):
                tracker = trackers[t_id]
                
                if t_id in matched_pairs:
                    # 匹配成功
                    d_idx = matched_pairs[t_id]
                    d_pos = detections[d_idx]
                    
                    measurement = np.array([[d_pos[0]], [d_pos[1]]], np.float32)
                    tracker.update(measurement)
                    frame_result[t_id] = d_pos
                else:
                    # 未匹配
                    tracker.increment_lost()
                    
                    if tracker.lost_count < 3:
                        # 惯性预测 update
                        tracker.kalman.statePost = tracker.kalman.statePre
                        frame_result[t_id] = tracker.get_position()
                    else:
                        # 冻结
                        frame_result[t_id] = tracker.get_position()

        tracking_results.append(frame_result)
        
        if frame_idx % 100 == 0:
             print(f"处理帧 {frame_idx}/{len(coordinate_frames)}")
    
    return tracking_results


def calculate_velocities_and_save(tracking_results, fps, Tv=1.0, output_csv_path=None):
    """计算每个时间窗口内的速度并保存最大速度到CSV文件"""
    if not tracking_results:
        return []
    
    frames_per_window = round(fps * Tv)  # 每个时间窗口的帧数（四舍五入）
    total_frames = len(tracking_results)
    num_windows = int(np.ceil(total_frames / frames_per_window))
    
    print(f"时间窗口设置: Tv={Tv}秒, 每窗口{frames_per_window}帧, 总共{num_windows}个窗口")
    
    window_results = []
    max_velocities = []
    
    for window_idx in range(num_windows):
        start_frame = window_idx * frames_per_window
        end_frame = min((window_idx + 1) * frames_per_window, total_frames)
        
        # 获取当前时间窗口的追踪结果
        window_tracking = tracking_results[start_frame:end_frame]
        
        # 计算这个窗口内每个目标的平均速度
        target_velocities = calculate_window_velocities(window_tracking, fps)
        
        # 找到最大速度
        if target_velocities:
            max_velocity = max(target_velocities.values()) if target_velocities.values() else 0
        else:
            max_velocity = 0
        
        window_result = {
            'window_idx': window_idx,
            'start_time': start_frame / fps,
            'end_time': end_frame / fps,
            'target_velocities': target_velocities,
            'max_velocity': max_velocity
        }
        
        window_results.append(window_result)
        max_velocities.append(max_velocity)
        
        #print(f"窗口{window_idx+1}: 时间{window_result['start_time']:.1f}-{window_result['end_time']:.1f}s, "
        #      f"最大速度: {max_velocity:.2f} cm/s")
    
    # 保存最大速度到CSV文件
    if output_csv_path:
        save_velocities_to_csv(window_results, output_csv_path)
    
    return window_results


def calculate_window_velocities(window_tracking, fps):
    """计算一个时间窗口内每个目标的平均速度"""
    target_velocities = {}
    
    if len(window_tracking) < 2:
        return target_velocities
    
    # 获取所有可能的目标ID
    all_target_ids = set()
    for frame_result in window_tracking:
        for target_id, position in enumerate(frame_result):
            if position is not None:
                all_target_ids.add(target_id)
    
    # 为每个目标计算平均速度
    for target_id in all_target_ids:
        positions = []
        frame_indices = []
        
        # 收集该目标在窗口内的所有有效位置
        for frame_idx, frame_result in enumerate(window_tracking):
            if target_id < len(frame_result) and frame_result[target_id] is not None:
                positions.append(frame_result[target_id])
                frame_indices.append(frame_idx)
        
        # 如果有足够的位置点，计算平均速度
        if len(positions) >= 2:
            total_distance = 0
            total_time = 0
            
            for i in range(1, len(positions)):
                # 计算相邻两点间的距离
                dx = positions[i][0] - positions[i-1][0]
                dy = positions[i][1] - positions[i-1][1]
                distance = np.sqrt(dx*dx + dy*dy)
                
                # 计算时间间隔
                dt = (frame_indices[i] - frame_indices[i-1]) / fps
                
                total_distance += distance
                total_time += dt
            
            # 计算平均速度
            if total_time > 0:
                avg_velocity = 0.0051 * total_distance / total_time  # 转换为cm/s
                target_velocities[target_id] = avg_velocity
    
    return target_velocities


def save_velocities_to_csv(window_results, output_csv_path):
    """保存速度结果到CSV文件，速度单位为cm/s"""
    try:
        with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['window_idx', 'start_time', 'end_time', 'max_velocity_cm_per_s', 'target_count', 'target_velocities']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for result in window_results:
                # 格式化目标速度信息
                target_vel_str = '; '.join([f'ID{tid}:{vel:.2f}' for tid, vel in result['target_velocities'].items()])
                
                writer.writerow({
                    'window_idx': result['window_idx'] + 1,  # 从1开始编号
                    'start_time': f"{result['start_time']:.2f}",
                    'end_time': f"{result['end_time']:.2f}",
                    'max_velocity_cm_per_s': f"{result['max_velocity']:.2f}",
                    'target_count': len(result['target_velocities']),
                    'target_velocities': target_vel_str
                })
        
        print(f"速度结果已保存到: {output_csv_path}")
        
    except Exception as e:
        print(f"保存CSV文件时出错: {e}")


def visualize_tracking_on_video(video_path, tracking_results, output_path=None):
    """在视频上可视化追踪结果"""
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"错误: 无法打开视频文件 {video_path}")
        return False
    
    # 获取视频属性
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"视频信息: {width}x{height}, {fps}fps, 总帧数: {total_frames}")
    
    # 设置输出视频（如果指定了输出路径）
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # 定义不同目标的颜色
    colors = [
        (255, 0, 0),    # 红色
        (0, 255, 0),    # 绿色
        (0, 0, 255),    # 蓝色
        (255, 255, 0),  # 青色
        (255, 0, 255),  # 紫色
        (0, 255, 255),  # 黄色
        (128, 0, 128),  # 紫色
        (255, 165, 0),  # 橙色
        (0, 128, 128),  # 青绿色
        (128, 128, 0),  # 橄榄色
    ]
    
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # 如果有对应帧的追踪结果
        if frame_idx < len(tracking_results):
            frame_result = tracking_results[frame_idx]
            
            # 绘制每个目标
            for target_id, position in enumerate(frame_result):
                if position is not None:  # 如果目标没有丢失
                    x, y = int(position[0]), int(position[1])
                    color = colors[target_id % len(colors)]
                    
                    # 绘制目标点
                    cv2.circle(frame, (x, y), 8, color, -1)
                    
                    # 绘制目标ID
                    cv2.putText(frame, f'ID{target_id}', (x+10, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # 添加帧号信息
        cv2.putText(frame, f'Frame: {frame_idx}', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # 显示帧
        cv2.imshow('Tracking Results', frame)
        
        # 保存帧（如果指定了输出路径）
        if out:
            out.write(frame)
        
        # 按 'q' 退出，按 's' 暂停
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.waitKey(0)  # 暂停直到按任意键
        
        frame_idx += 1
        
        # 显示进度
        if frame_idx % 100 == 0:
            print(f"已处理 {frame_idx}/{min(total_frames, len(tracking_results))} 帧")
    
    # 清理资源
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    
    print(f"视频处理完成，共处理了 {frame_idx} 帧")
    return True

def calculate_target_count_v2(coordinate_counts):
    """
    计算目标数量：
    1. 统计每个目标个数出现的次数
    2. 从大到小轮询目标个数
    3. 如果出现的次数超过总帧数的20%，则选定该数量并停止
    """
    if not coordinate_counts:
        return 0
        
    total_frames = len(coordinate_counts)
    threshold = total_frames * 0.2
    
    # 统计频次
    count_counter = Counter(coordinate_counts)
    
    # 从大到小排序目标个数
    sorted_counts = sorted(count_counter.keys(), reverse=True)
    
    target_count = 0
    for count in sorted_counts:
        frequency = count_counter[count]
        if frequency > threshold:
            target_count = count
            print(f"选定目标数量: {target_count} (出现频率: {frequency}/{total_frames}, {frequency/total_frames*100:.1f}%)")
            break
            
    if target_count == 0 and sorted_counts:
        # Fallback to most common if no count exceeds 20%
        target_count = count_counter.most_common(1)[0][0]
        print(f"没有频率超过20%的目标数量，回退使用众数: {target_count}")

    return target_count


def simple_hungarian_tracking(coordinate_frames, target_count):
    """
    使用匈牙利匹配进行简单的多目标追踪（无卡尔曼滤波）
    目标数量固定为 target_count
    
    改进策略：
    1. 初始补齐：找到首个满足 target_count 的帧进行初始化，并用该帧坐标回填之前的帧。
    2. 漏检处理：中间帧若有目标未匹配到检测点，使用上一帧的坐标补齐。
    3. 多检处理：多余的检测点忽略。
    """
    if not coordinate_frames or target_count <= 0:
        return []
        
    tracking_results = []
    
    # 状态：当前所有目标的坐标
    # 初始化为 None
    trackers = [None] * target_count
    
    # 寻找初始化帧（第一帧有检测点的帧，或者第一帧有>=target_count个点的帧）
    initialized = False
    
    for frame_idx, detections in enumerate(coordinate_frames):
        frame_result = [None] * target_count
        
        if not initialized:
            if len(detections) >= target_count:
                # 初始化：按X坐标排序取前 target_count 个
                sorted_detections = sorted(detections, key=lambda p: p[0])
                for i in range(target_count):
                    trackers[i] = sorted_detections[i]
                    frame_result[i] = sorted_detections[i]
                initialized = True
                print(f"在第 {frame_idx} 帧初始化了 {target_count} 个追踪器")
                
                # 回填：把前面漏检的帧都补齐为当前这一帧的坐标
                if tracking_results:
                    print(f"回填处理：前 {len(tracking_results)} 帧使用第 {frame_idx} 帧的坐标补齐")
                    backfill_coords = list(sorted_detections[:target_count])
                    for prev_idx in range(len(tracking_results)):
                        tracking_results[prev_idx] = list(backfill_coords)
            else:
                # 在初始化之前，结果暂时留空 (如果不初始化，最终可能全为空，或被回填)
                pass
        else:
            if detections:
                # 计算距离矩阵 (Trackers x Detections)
                cost_matrix = np.zeros((target_count, len(detections)))
                
                for t_id in range(target_count):
                    t_pos = trackers[t_id]
                    # t_pos 理论上不为空，因为初始化后我们会维护它
                    if t_pos is None:
                         cost_matrix[t_id, :] = 1e6 # 极大值
                    else:
                        for d_id, d_pos in enumerate(detections):
                            dist = np.sqrt((t_pos[0]-d_pos[0])**2 + (t_pos[1]-d_pos[1])**2)
                            cost_matrix[t_id, d_id] = dist
                            
                # 匈牙利匹配
                row_indices, col_indices = linear_sum_assignment(cost_matrix)
                
                matched_trackers = set()
                
                for row_idx, col_idx in zip(row_indices, col_indices):
                    # 距离阈值，例如300，避免跨越太远
                    if cost_matrix[row_idx, col_idx] < 300: 
                        pos = detections[col_idx]
                        trackers[row_idx] = pos # 更新最后已知位置
                        frame_result[row_idx] = pos
                        matched_trackers.add(row_idx)
                
                # 处理未匹配的目标（漏检的情况）
                for t_id in range(target_count):
                    if t_id not in matched_trackers:
                        # 使用前一帧的结果（即当前trackers中保存的位置）补上
                        frame_result[t_id] = trackers[t_id]
                
                # 多检（detections中未被匹配的点）会自动被忽略
                
            else:
                # 如果当前帧没有任何检测点，所有目标使用上一帧位置（漏检）
                for t_id in range(target_count):
                    frame_result[t_id] = trackers[t_id]
                
        tracking_results.append(frame_result)
        
    return tracking_results


def ByteTrack(coordinate_frames, target_count):
    """
    ByteTrack算法实现 (针对点追踪优化)
    核心策略:
    1. 第一轮关联 (Strict): 仅匹配高置信度(距离近、运动一致)的目标。
       作用: 锁定运动平稳的"简单"目标，防止被干扰。
    2. 第二轮关联 (Loose): 在剩余目标和剩余检测点中尝试匹配。
       作用: 找回运动突变或被遮挡后刚出现的目标。
    """
    if not coordinate_frames or target_count <= 0:
        return []
    
    tracking_results = []
    trackers = [None] * target_count
    initialized = False
    
    # 参数配置
    # 第一轮：严格匹配
    strict_gate = 60.0        # 严格门限 (像素)
    strict_dir_weight = 20.0  # 严格方向权重
    strict_vel_weight = 2.0   # 严格速度权重
    
    # 第二轮：宽松匹配
    loose_gate = 300.0        # 宽松门限
    loose_dir_weight = 5.0    # 宽松方向权重
    
    print(f"开始ByteTrack (Fixed ID)，目标数量: {target_count}")

    for frame_idx, detections in enumerate(coordinate_frames):
        frame_result = [None] * target_count
        
        # === 初始化 ===
        if not initialized:
            if len(detections) >= target_count:
                sorted_detections = sorted(detections, key=lambda p: p[0])
                for i in range(target_count):
                    kt = KalmanTracker(sorted_detections[i])
                    # 确保参数适合
                    kt.kalman.processNoiseCov = 0.01 * np.eye(4, dtype=np.float32)
                    kt.kalman.measurementNoiseCov = 5 * np.eye(2, dtype=np.float32)
                    kt.id = i
                    trackers[i] = kt
                    frame_result[i] = sorted_detections[i]
                initialized = True
                print(f"在第 {frame_idx} 帧初始化 ByteTrack")
                
                # 回填
                if tracking_results:
                    backfill = list(sorted_detections[:target_count])
                    for prev_idx in range(len(tracking_results)):
                        tracking_results[prev_idx] = list(backfill)
            else:
                pass
        
        # === 追踪阶段 ===
        else:
            # 1. 预测
            predict_positions = []
            tracker_stats = []
            
            for i in range(target_count):
                tracker = trackers[i]
                if tracker.lost_count < 3:
                    pred = tracker.predict()
                    pos = (float(pred[0]), float(pred[1]))
                else:
                    pos = tracker.get_position()
                
                # 提取状态
                v_x = float(tracker.kalman.statePost[2])
                v_y = float(tracker.kalman.statePost[3])
                speed = np.sqrt(v_x**2 + v_y**2)
                
                predict_positions.append(pos)
                tracker_stats.append({'pos': pos, 'v': (v_x, v_y), 'speed': speed, 'last_pos': tracker.get_position()})

            if not detections:
                # 无检测点，全丢
                for i in range(target_count):
                    trackers[i].increment_lost()
                    frame_result[i] = trackers[i].get_position()
                tracking_results.append(frame_result)
                continue

            # 2. 关联准备
            # 所有 Trackers 和 Detections 参与第一轮
            unmatched_trackers = set(range(target_count))
            unmatched_detections = set(range(len(detections)))
            matched_pairs = {}
            
            # --- Round 1: Strict Matching ---
            # 只匹配符合 Strict Gate & Motion Constraints 的
            t_indices_1 = list(unmatched_trackers)
            d_indices_1 = list(unmatched_detections)
            
            if t_indices_1 and d_indices_1:
                cost_matrix = np.zeros((len(t_indices_1), len(d_indices_1)))
                
                for r, t_idx in enumerate(t_indices_1):
                    t_stat = tracker_stats[t_idx]
                    t_pos = predict_positions[t_idx]
                    
                    for c, d_idx in enumerate(d_indices_1):
                        d_pos = detections[d_idx]
                        dist = np.sqrt((t_pos[0]-d_pos[0])**2 + (t_pos[1]-d_pos[1])**2)
                        
                        if dist > strict_gate:
                            cost_matrix[r, c] = 1e6 # Gated
                            continue
                        
                        cost = dist
                        
                        # 强运动约束
                        if t_stat['speed'] > 0.2:
                            dx = d_pos[0] - t_stat['last_pos'][0]
                            dy = d_pos[1] - t_stat['last_pos'][1]
                            d_len = np.sqrt(dx**2 + dy**2)
                            
                            if d_len > 0:
                                # 方向
                                cos_sim = (t_stat['v'][0]*dx + t_stat['v'][1]*dy) / (t_stat['speed']*d_len)
                                cost += strict_dir_weight * (1.0 - cos_sim)
                                # 速度大小
                                vel_diff = abs(d_len - t_stat['speed'])
                                cost += strict_vel_weight * vel_diff
                                
                        cost_matrix[r, c] = cost
                
                # Hungarian 1
                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                
                for r, c in zip(row_ind, col_ind):
                    if cost_matrix[r, c] < 1e5: # Accepted
                        t_id = t_indices_1[r]
                        d_id = d_indices_1[c]
                        matched_pairs[t_id] = d_id
                        unmatched_trackers.remove(t_id)
                        unmatched_detections.remove(d_id)

            # --- Round 2: Loose Matching ---
            # 剩余的 Trackers 匹配剩余的 Detections
            t_indices_2 = list(unmatched_trackers)
            d_indices_2 = list(unmatched_detections)
            
            if t_indices_2 and d_indices_2:
                cost_matrix = np.zeros((len(t_indices_2), len(d_indices_2)))
                
                for r, t_idx in enumerate(t_indices_2):
                    t_pos = predict_positions[t_idx]
                    t_stat = tracker_stats[t_idx]
                    
                    for c, d_idx in enumerate(d_indices_2):
                        d_pos = detections[d_idx]
                        dist = np.sqrt((t_pos[0]-d_pos[0])**2 + (t_pos[1]-d_pos[1])**2)
                        
                        if dist > loose_gate:
                            cost_matrix[r, c] = 1e6
                            continue
                        
                        cost = dist
                        # 弱运动约束 (主要靠距离拉回)
                        if t_stat['speed'] > 1.0:
                             dx = d_pos[0] - t_stat['last_pos'][0]
                             dy = d_pos[1] - t_stat['last_pos'][1]
                             d_len = np.sqrt(dx**2 + dy**2)
                             if d_len > 0:
                                 cos_sim = (t_stat['v'][0]*dx + t_stat['v'][1]*dy) / (t_stat['speed']*d_len)
                                 cost += loose_dir_weight * (1.0 - cos_sim)
                                 
                        cost_matrix[r, c] = cost
                        
                # Hungarian 2
                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                
                for r, c in zip(row_ind, col_ind):
                    if cost_matrix[r, c] < 1e5:
                        t_id = t_indices_2[r]
                        d_id = d_indices_2[c]
                        matched_pairs[t_id] = d_id
                        unmatched_trackers.remove(t_id)
                        unmatched_detections.remove(d_id)
            
            # 3. 更新状态
            for i in range(target_count):
                if i in matched_pairs:
                    d_idx = matched_pairs[i]
                    d_pos = detections[d_idx]
                    meas = np.array([[d_pos[0]], [d_pos[1]]], np.float32)
                    trackers[i].update(meas)
                    frame_result[i] = d_pos
                else:
                    trackers[i].increment_lost()
                    if trackers[i].lost_count < 3:
                        trackers[i].kalman.statePost = trackers[i].kalman.statePre
                        frame_result[i] = trackers[i].get_position()
                    else:
                        frame_result[i] = trackers[i].get_position()
        
        tracking_results.append(frame_result)
        if frame_idx % 100 == 0:
             print(f"处理帧 {frame_idx}/{len(coordinate_frames)}")

    return tracking_results


def save_tracking_coordinates(tracking_results, output_path):
    """保存追踪坐标到CSV，每个目标两列"""
    if not tracking_results:
        return
        
    try:
        num_targets = len(tracking_results[0])
        
        with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            
            # 写入表头
            header = []
            for i in range(num_targets):
                header.extend([f'Target_{i}_X', f'Target_{i}_Y'])
            writer.writerow(header)
            
            # 写入数据
            for frame_result in tracking_results:
                row = []
                for pos in frame_result:
                    if pos is None:
                        row.extend(['', '']) # 空值
                    else:
                        row.extend([f"{pos[0]:.2f}", f"{pos[1]:.2f}"])
                writer.writerow(row)
                
        print(f"追踪结果已保存到: {output_path}")
    except Exception as e:
        print(f"保存CSV出错: {e}")


def process_csv_tracking(csv_path, output_csv_path):
    """
    处理CSV文件进行追踪 (Target Count Logic v2 + Simple Hungarian)
    
    返回:
    tracking_results: 追踪结果列表 (如果成功)
    None: 如果失败
    """
    try:
        print(f"开始处理CSV文件: {csv_path}")
        row_vectors = read_csv_to_vectors(csv_path)
        if not row_vectors:
            print("CSV文件为空或没有有效数据")
            return None
            
        # 解析坐标
        coordinate_frames, coordinate_counts, _ = parse_coordinates(row_vectors)
        
        # 计算目标数量 (新逻辑)
        target_count = calculate_target_count_v2(coordinate_counts)
        if target_count <= 0:
            print("无法确定目标数量")
            return None
            
        print(f"\n开始简单匈牙利追踪，目标数量: {target_count}")
        tracking_results = ByteTrack(coordinate_frames, target_count)
        
        if not tracking_results:
            print("追踪失败")
            return None
            
        print(f"追踪完成，共处理了 {len(tracking_results)} 帧")
        
        # 保存结果
        save_tracking_coordinates(tracking_results, output_csv_path)
        process_sleep_monitor(output_csv_path)  # 调用睡眠监测处理
        
        return tracking_results
        
    except Exception as e:
        print(f"处理文件时发生错误: {e}")
        return None

  
def main():
    """主函数，输入CSV文件路径并读取数据"""
    # 1. 定义路径
    csv_path = r'Z:\test\20250807_143303_pro_video\0.csv'
    video_path = r'Z:\test\20250807_143303.mp4'
    output_csv_path = r'Z:\test\20250807_143303_path\0.csv'
    
    # 2. 确保输出目录存在
    output_dir = os.path.dirname(output_csv_path)
    if not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir)
            print(f"已创建输出目录: {output_dir}")
        except OSError as e:
            print(f"创建目录失败 {output_dir}: {e}")
            return

    # 3. 执行追踪处理
    print(f"\n===== 开始执行追踪处理 =====")
    tracking_results = process_csv_tracking(csv_path, output_csv_path)

    # 4. 如果追踪成功，在视频上绘制结果
    if tracking_results:
        print(f"\n===== 开始视频可视化 =====")
        print(f"追踪结果已生成 (保存至 {output_csv_path})")
        print("正在准备视频可视化...")
        
        # 自动生成可视化视频的输出路径
        output_video_path = video_path.replace('.mp4', '_tracked_v2.mp4')
        
        # 检查视频文件是否存在
        if not os.path.exists(video_path):
             print(f"警告: 视频文件 {video_path} 不存在，无法进行可视化。")
        else:
             success = visualize_tracking_on_video(video_path, tracking_results, output_video_path)
             if success:
                 print(f"视频可视化完成！输出保存为: {output_video_path}")
             else:
                 print("视频可视化失败")
    else:
        print("追踪处理失败，无法进行视频可视化")


if __name__ == "__main__":
    main()