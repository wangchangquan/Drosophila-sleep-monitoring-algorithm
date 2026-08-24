import os
import csv
import re
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from collections import defaultdict
import time
import cv2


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


def find_vertical_segments_fast(file_path, min_length=3000, max_xy_error=20, max_gap=30):
    """
    优化版本：快速找到CSV文件中长度大于min_length的垂直线段
    使用网格分桶和向量化操作提高性能
    
    参数:
    file_path: CSV文件路径
    min_length: 最小线段长度（Z方向）
    max_xy_error: (x,y)坐标允许的最大误差
    max_gap: 允许的最大断裂距离
    
    返回:
    segments: 列表，每个元素包含(center_point, start_row, end_row)
    """
    start_time = time.time()
    
    # 读取数据
    row_vectors = read_csv_to_vectors(file_path)
    print(f"数据读取完成，耗时: {time.time() - start_time:.2f}秒")
    
    if not row_vectors:
        return []
    
    # 快速构建点云 - 使用numpy向量化操作
    all_points = []
    all_rows = []
    
    for row_idx, row in enumerate(row_vectors):
        if len(row) >= 2 and len(row) % 2 == 0:
            # 向量化处理：一次性处理整行
            row_array = np.array(row)
            x_coords = row_array[::2]   # 偶数索引：x坐标
            y_coords = row_array[1::2]  # 奇数索引：y坐标
            
            all_points.extend(zip(x_coords, y_coords))
            all_rows.extend([row_idx] * len(x_coords))
    
    if not all_points:
        return []
    
    # 转换为numpy数组，提高后续处理速度
    points_xy = np.array(all_points)
    points_z = np.array(all_rows)
    
    print(f"点云构建完成，共{len(points_xy)}个点，耗时: {time.time() - start_time:.2f}秒")
    
    # 使用网格分桶进行快速聚类
    clustering_start = time.time()
    
    # 计算网格大小
    grid_size = max_xy_error
    min_x, min_y = points_xy.min(axis=0)
    max_x, max_y = points_xy.max(axis=0)
    
    # 将点分配到网格
    grid_x = ((points_xy[:, 0] - min_x) / grid_size).astype(int)
    grid_y = ((points_xy[:, 1] - min_y) / grid_size).astype(int)
    
    # 创建网格键
    grid_keys = grid_x * 10000 + grid_y  # 简单的哈希
    
    # 按网格分组
    unique_keys = np.unique(grid_keys)
    
    print(f"网格聚类完成，共{len(unique_keys)}个网格，耗时: {time.time() - clustering_start:.2f}秒")
    
    vertical_segments = []
    analysis_start = time.time()
    
    for key in unique_keys:
        # 获取当前网格的所有点
        mask = grid_keys == key
        cluster_xy = points_xy[mask]
        cluster_z = points_z[mask]
        
        if len(cluster_z) < min_length:
            continue
        
        # 在网格内进行精细聚类（处理网格边界问题）
        sub_groups = []
        unvisited = np.ones(len(cluster_xy), dtype=bool)
        
        for i in range(len(cluster_xy)):
            if not unvisited[i]:
                continue
                
            # 寻找邻近点
            current_group = [i]
            unvisited[i] = False
            
            for j in range(i + 1, len(cluster_xy)):
                if not unvisited[j]:
                    continue
                    
                # 计算距离
                dist = np.sqrt(np.sum((cluster_xy[i] - cluster_xy[j]) ** 2))
                if dist <= max_xy_error:
                    current_group.append(j)
                    unvisited[j] = False
            
            if len(current_group) >= min_length:
                sub_groups.append(current_group)
        
        # 分析每个子组
        for group_indices in sub_groups:
            group_z = cluster_z[group_indices]
            group_xy = cluster_xy[group_indices]
            
            if len(group_z) < min_length:
                continue
            
            # 按z坐标排序
            sort_indices = np.argsort(group_z)
            sorted_z = group_z[sort_indices]
            sorted_xy = group_xy[sort_indices]
            
            # 快速查找连续线段 - 使用numpy diff
            z_diff = np.diff(sorted_z)
            break_points = np.where(z_diff > max_gap)[0]
            
            # 分割线段
            segment_starts = np.concatenate([[0], break_points + 1])
            segment_ends = np.concatenate([break_points + 1, [len(sorted_z)]])
            
            for start_idx, end_idx in zip(segment_starts, segment_ends):
                segment_length = end_idx - start_idx
                
                if segment_length >= min_length:
                    segment_xy = sorted_xy[start_idx:end_idx]
                    segment_z = sorted_z[start_idx:end_idx]
                    
                    # 计算线段属性
                    center_x = np.mean(segment_xy[:, 0])
                    center_y = np.mean(segment_xy[:, 1])
                    center_z = np.mean(segment_z)
                    
                    vertical_segments.append({
                        'center_point': (center_x, center_y, center_z),
                        'start_row': int(np.min(segment_z)),
                        'end_row': int(np.max(segment_z)),
                        'length': int(np.max(segment_z) - np.min(segment_z) + 1),
                        'point_count': len(segment_z),
                        'grid_key': key
                    })
    
    # ---------------------------------------------------------
    # 新增：融合 vertical_segments
    # ---------------------------------------------------------
    if vertical_segments:
        # 先按 start_row 排序，便于顺序融合
        vertical_segments.sort(key=lambda x: x['start_row'])
        
        merged_segments = []
        if len(vertical_segments) > 0:
            current_seg = vertical_segments[0]
            
            for next_seg in vertical_segments[1:]:
                # 计算中心点距离
                curr_center = current_seg['center_point']
                next_center = next_seg['center_point']
                dist = np.sqrt((curr_center[0] - next_center[0])**2 + 
                               (curr_center[1] - next_center[1])**2)
                
                # 计算帧间隔
                frame_gap = next_seg['start_row'] - current_seg['end_row']
                
                # 判断融合条件：中心距离 < 10 且 帧间隔 < 60
                if dist < 10 and frame_gap < 60:
                    # 融合两个segment
                    # 更新中心点 (加权平均，或者简单平均)
                    total_points = current_seg['point_count'] + next_seg['point_count']
                    w1 = current_seg['point_count'] / total_points
                    w2 = next_seg['point_count'] / total_points
                    
                    new_center_x = curr_center[0] * w1 + next_center[0] * w2
                    new_center_y = curr_center[1] * w1 + next_center[1] * w2
                    new_center_z = curr_center[2] * w1 + next_center[2] * w2 # Z坐标也平均一下
                    
                    current_seg['center_point'] = (new_center_x, new_center_y, new_center_z)
                    current_seg['end_row'] = max(current_seg['end_row'], next_seg['end_row'])
                    current_seg['length'] = current_seg['end_row'] - current_seg['start_row'] + 1
                    current_seg['point_count'] += next_seg['point_count']
                    # grid_key 可以保留原来的或者更新
                else:
                    merged_segments.append(current_seg)
                    current_seg = next_seg
            
            merged_segments.append(current_seg)
        vertical_segments = merged_segments

    # ---------------------------------------------------------
    # 新增：匹配线段所属的目标ID
    # ---------------------------------------------------------
    print("开始匹配线段归属目标...")
    match_start_time = time.time()
    
    for segment in vertical_segments:
        start_row = segment['start_row']
        end_row = segment['end_row']
        center_x = segment['center_point'][0]
        center_y = segment['center_point'][1]
        
        # 降采样，每10帧取一帧进行比对
        sample_step = 10
        frames_to_check = range(start_row, end_row + 1, sample_step)
        
        target_errors = defaultdict(list)
        
        # 遍历采样帧，计算该线段中心点与各目标轨迹的距离
        for f_idx in frames_to_check:
            if f_idx < len(row_vectors):
                row = row_vectors[f_idx]
                # 每两列为一个目标
                num_targets_in_row = len(row) // 2
                
                for t_id in range(num_targets_in_row):
                    try:
                        tx = row[t_id * 2]
                        ty = row[t_id * 2 + 1]
                        
                        dist = np.sqrt((tx - center_x)**2 + (ty - center_y)**2)
                        target_errors[t_id].append(dist)
                    except IndexError:
                        continue
        
        # 找出平均距离最小的目标ID
        best_id = -1
        min_dist = float('inf')
        
        for t_id, errors in target_errors.items():
            if errors:
                avg_dist = sum(errors) / len(errors)
                if avg_dist < min_dist:
                    min_dist = avg_dist
                    best_id = t_id
        
        segment['target_id'] = best_id
        segment['match_error'] = min_dist
        # print(f"Segment length {segment['length']} matched to Target {best_id} with error {min_dist:.2f}")

    print(f"目标匹配完成，耗时: {time.time() - match_start_time:.2f}秒")
    # ---------------------------------------------------------

    total_time = time.time() - start_time
    print(f"线段分析完成，总耗时: {total_time:.2f}秒")
    print(f"找到 {len(vertical_segments)} 个垂直线段")
    
    return vertical_segments


def find_vertical_segments_ultra_fast(file_path, min_length=3000, max_xy_error=20, max_gap=30):
    """
    超高速版本：专门针对大数据集优化
    使用分块处理和近似算法
    """
    start_time = time.time()
    
    # 分块读取数据，避免内存溢出
    print("开始分块读取数据...")
    chunk_size = 10000
    all_segments = []
    
    with open(file_path, 'r') as file:
        chunk_data = []
        row_idx = 0
        
        for line in file:
            row = re.split(r'[,\s]+', line.strip())
            row = [x.strip('"') for x in row]
            try:
                row = [float(x) for x in row if x]
                if len(row) >= 2 and len(row) % 2 == 0:
                    chunk_data.append((row_idx, row))
            except ValueError:
                pass
            
            row_idx += 1
            
            # 处理完整的块
            if len(chunk_data) >= chunk_size:
                chunk_segments = process_chunk_fast(chunk_data, min_length, max_xy_error, max_gap)
                all_segments.extend(chunk_segments)
                chunk_data = []
                print(f"处理到第 {row_idx} 行...")
        
        # 处理最后一块
        if chunk_data:
            chunk_segments = process_chunk_fast(chunk_data, min_length, max_xy_error, max_gap)
            all_segments.extend(chunk_segments)
    
    # 合并相邻的线段
    merged_segments = merge_adjacent_segments(all_segments, max_xy_error, max_gap)
    
    total_time = time.time() - start_time
    print(f"超高速算法完成，总耗时: {total_time:.2f}秒")
    print(f"找到 {len(merged_segments)} 个垂直线段")
    
    return merged_segments


def process_chunk_fast(chunk_data, min_length, max_xy_error, max_gap):
    """快速处理数据块"""
    if not chunk_data:
        return []
    
    # 构建点云
    points = []
    for row_idx, row in chunk_data:
        for i in range(0, len(row), 2):
            if i + 1 < len(row):
                points.append((row[i], row[i+1], row_idx))
    
    if len(points) < min_length:
        return []
    
    points = np.array(points)
    
    # 使用KD树或网格快速聚类
    return fast_cluster_and_segment(points, min_length, max_xy_error, max_gap)


def fast_cluster_and_segment(points, min_length, max_xy_error, max_gap):
    """快速聚类和分段"""
    if len(points) == 0:
        return []
    
    # 简化版聚类：使用固定网格
    grid_size = max_xy_error / 2  # 更细的网格
    min_x, min_y = points[:, :2].min(axis=0)
    
    # 网格索引
    grid_x = ((points[:, 0] - min_x) / grid_size).astype(int)
    grid_y = ((points[:, 1] - min_y) / grid_size).astype(int)
    grid_keys = grid_x * 10000 + grid_y
    
    segments = []
    unique_keys = np.unique(grid_keys)
    
    for key in unique_keys:
        mask = grid_keys == key
        cluster_points = points[mask]
        
        if len(cluster_points) < min_length:
            continue
        
        # 按z排序
        sorted_indices = np.argsort(cluster_points[:, 2])
        sorted_points = cluster_points[sorted_indices]
        
        # 找连续段
        z_values = sorted_points[:, 2]
        breaks = np.where(np.diff(z_values) > max_gap)[0]
        
        start_idx = 0
        for break_idx in np.concatenate([breaks, [len(z_values)-1]]):
            end_idx = break_idx + 1
            
            if end_idx - start_idx >= min_length:
                segment_points = sorted_points[start_idx:end_idx]
                
                center_x = np.mean(segment_points[:, 0])
                center_y = np.mean(segment_points[:, 1])
                center_z = np.mean(segment_points[:, 2])
                
                segments.append({
                    'center_point': (center_x, center_y, center_z),
                    'start_row': int(segment_points[0, 2]),
                    'end_row': int(segment_points[-1, 2]),
                    'length': int(segment_points[-1, 2] - segment_points[0, 2] + 1),
                    'point_count': len(segment_points)
                })
            
            start_idx = end_idx
    
    return segments


def merge_adjacent_segments(segments, max_xy_error, max_gap):
    """合并相邻的线段"""
    if not segments:
        return segments
    
    # 按位置分组
    merged = []
    segments = sorted(segments, key=lambda s: s['start_row'])
    
    i = 0
    while i < len(segments):
        current = segments[i]
        
        # 寻找可以合并的相邻线段
        j = i + 1
        while j < len(segments):
            next_seg = segments[j]
            
            # 检查是否可以合并
            xy_dist = np.sqrt((current['center_point'][0] - next_seg['center_point'][0])**2 + 
                             (current['center_point'][1] - next_seg['center_point'][1])**2)
            z_gap = next_seg['start_row'] - current['end_row']
            
            if xy_dist <= max_xy_error and z_gap <= max_gap:
                # 合并线段
                current = {
                    'center_point': (
                        (current['center_point'][0] + next_seg['center_point'][0]) / 2,
                        (current['center_point'][1] + next_seg['center_point'][1]) / 2,
                        (current['center_point'][2] + next_seg['center_point'][2]) / 2
                    ),
                    'start_row': min(current['start_row'], next_seg['start_row']),
                    'end_row': max(current['end_row'], next_seg['end_row']),
                    'length': max(current['end_row'], next_seg['end_row']) - min(current['start_row'], next_seg['start_row']) + 1,
                    'point_count': current['point_count'] + next_seg['point_count']
                }
                j += 1
            else:
                break
        
        merged.append(current)
        i = j if j > i + 1 else i + 1
    
    return merged


def find_vertical_segments(file_path, min_length=3000, max_xy_error=20, max_gap=30):
    """
    原始版本（保留作为备用）
    """
    print("使用原始算法...")
    return find_vertical_segments_original(file_path, min_length, max_xy_error, max_gap)


def find_vertical_segments_original(file_path, min_length=3000, max_xy_error=20, max_gap=30):
    """
    找到CSV文件中长度大于min_length的垂直线段
    
    参数:
    file_path: CSV文件路径
    min_length: 最小线段长度（Z方向）
    max_xy_error: (x,y)坐标允许的最大误差
    max_gap: 允许的最大断裂距离
    
    返回:
    segments: 列表，每个元素包含(center_point, start_row, end_row)
    """
    # 读取数据
    row_vectors = read_csv_to_vectors(file_path)
    
    # 解析所有点，构建三维点云
    points_3d = []  # [(x, y, z), ...]
    point_to_row = []  # 记录每个点对应的行号
    
    for row_idx, row in enumerate(row_vectors):
        if len(row) % 2 != 0:  # 确保是偶数个元素
            continue
        
        # 将行数据解析为(x,y)坐标对
        for i in range(0, len(row), 2):
            if i + 1 < len(row):
                x, y = row[i], row[i + 1]
                points_3d.append((x, y, row_idx))  # z坐标就是行号
                point_to_row.append(row_idx)
    
    if not points_3d:
        return []
    
    points_3d = np.array(points_3d)
    
    # 按(x,y)坐标分组，找到可能的垂直线段
    xy_groups = defaultdict(list)
    
    for i, (x, y, z) in enumerate(points_3d):
        # 找到所有与当前点(x,y)距离小于max_xy_error的点
        key_found = False
        for key_x, key_y in xy_groups.keys():
            if np.sqrt((x - key_x)**2 + (y - key_y)**2) <= max_xy_error:
                xy_groups[(key_x, key_y)].append((x, y, z, i))
                key_found = True
                break
        
        if not key_found:
            xy_groups[(x, y)].append((x, y, z, i))
    
    # 分析每个组，找到垂直线段
    vertical_segments = []
    
    for (key_x, key_y), group_points in xy_groups.items():
        if len(group_points) < min_length:
            continue
        
        # 按z坐标排序
        group_points.sort(key=lambda p: p[2])
        
        # 查找连续的线段（允许断裂）
        segments_in_group = []
        current_segment = [group_points[0]]
        
        for i in range(1, len(group_points)):
            prev_z = current_segment[-1][2]
            curr_z = group_points[i][2]
            
            # 如果断裂距离小于max_gap，继续当前线段
            if curr_z - prev_z <= max_gap:
                current_segment.append(group_points[i])
            else:
                # 断裂太大，结束当前线段，开始新线段
                if len(current_segment) >= min_length:
                    segments_in_group.append(current_segment)
                current_segment = [group_points[i]]
        
        # 处理最后一个线段
        if len(current_segment) >= min_length:
            segments_in_group.append(current_segment)
        
        # 将符合条件的线段添加到结果中
        for segment in segments_in_group:
            if len(segment) >= min_length:
                # 计算线段的中心点
                xs = [p[0] for p in segment]
                ys = [p[1] for p in segment]
                zs = [p[2] for p in segment]
                
                center_x = np.mean(xs)
                center_y = np.mean(ys)
                center_z = np.mean(zs)
                
                start_row = int(min(zs))
                end_row = int(max(zs))
                
                vertical_segments.append({
                    'center_point': (center_x, center_y, center_z),
                    'start_row': start_row,
                    'end_row': end_row,
                    'length': end_row - start_row + 1,
                    'point_count': len(segment),
                    'points': segment
                })
    
    return vertical_segments


def visualize_point_cloud_and_segments(file_path, segments):
    """
    可视化点云和找到的垂直线段
    """
    # 读取所有数据
    row_vectors = read_csv_to_vectors(file_path)
    
    # 构建完整的点云
    all_points = []
    for row_idx, row in enumerate(row_vectors):
        if len(row) % 2 != 0:
            continue
        for i in range(0, len(row), 2):
            if i + 1 < len(row):
                x, y = row[i], row[i + 1]
                all_points.append((x, y, row_idx))
    
    if not all_points:
        print("没有找到有效的点数据")
        return
    
    all_points = np.array(all_points)
    
    # 创建3D图形
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制所有点（浅色）
    ax.scatter(all_points[:, 0], all_points[:, 1], all_points[:, 2], 
               c='lightblue', alpha=0.3, s=1, label='所有点')
    
    # 绘制找到的垂直线段
    colors = plt.cm.tab10(np.linspace(0, 1, len(segments)))
    
    for i, segment in enumerate(segments):
        points = np.array(segment['points'])
        
        # 绘制线段上的点
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                   c=[colors[i]], s=10, alpha=0.8, 
                   label=f'线段{i+1} (长度:{segment["length"]})')
        
        # 绘制中心点
        center = segment['center_point']
        ax.scatter([center[0]], [center[1]], [center[2]], 
                   c='red', s=100, marker='*')
    
    ax.set_xlabel('X坐标')
    ax.set_ylabel('Y坐标')
    ax.set_zlabel('Z坐标（行号）')
    ax.set_title(f'点云和垂直线段可视化\n找到{len(segments)}个垂直线段')
    
    if len(segments) <= 10:  # 只有当线段数量不太多时才显示图例
        ax.legend()
    
    plt.tight_layout()
    plt.show()
    
    # 打印详细信息
    print(f"\n找到 {len(segments)} 个垂直线段:")
    for i, segment in enumerate(segments):
        center = segment['center_point']
        print(f"线段 {i+1}:")
        print(f"  中心点: ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})")
        print(f"  起始行: {segment['start_row']}")
        print(f"  终止行: {segment['end_row']}")
        print(f"  长度: {segment['length']}")
        print(f"  点数: {segment['point_count']}")
        print()


def create_save_directory(csv_file_path):
    """
    为CSV文件创建保存目录
    
    参数:
    csv_file_path: CSV文件路径
    
    返回:
    str: 保存目录路径
    """
    csv_dir = os.path.dirname(csv_file_path)
    #csv_name = os.path.splitext(os.path.basename(csv_file_path))[0]
    save_dir = os.path.join(csv_dir, 'seg')
    
    # 创建目录（如果不存在）
    os.makedirs(save_dir, exist_ok=True)
    print(f"创建保存目录: {save_dir}")
    
    return save_dir


def save_segments_to_csv(csv_file_path, segments, save_dir):
    """
    将segments保存到CSV文件中
    
    参数:
    csv_file_path: 原始CSV文件路径
    segments: 垂直线段列表
    save_dir: 保存目录
    
    返回:
    str: 保存的CSV文件路径
    """
    if not segments:
        print("没有segments数据，跳过保存")
        return None
    
    # 构建输出CSV文件名
    csv_name = os.path.splitext(os.path.basename(csv_file_path))[0]
    output_csv_path = os.path.join(save_dir, f"{csv_name}.csv")
    
    try:
        with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            
            # 写入标题行
            writer.writerow(['segment_id', 'center_x', 'center_y', 'start_frame', 'end_frame','length','point_count'])
            
            # 写入每个segment的数据
            for i, segment in enumerate(segments):
                center_x = segment['center_point'][0]
                center_y = segment['center_point'][1]
                start_frame = segment['start_row']
                end_frame = segment['end_row']
                length = segment['length']
                point_count = segment['point_count']
                id=segment['target_id']
                writer.writerow([id, center_x, center_y, start_frame, end_frame, length, point_count])

        print(f"Segments已保存到: {output_csv_path}")
        return output_csv_path
        
    except Exception as e:
        print(f"保存segments CSV文件失败: {e}")
        return None


def find_and_process_video(csv_file_path, segments, save_dir):
    """
    找到与CSV同名的AVI文件，并在视频上标记垂直线段
    
    参数:
    csv_file_path: CSV文件路径
    segments: 找到的垂直线段列表
    save_dir: 保存目录
    
    返回:
    str: 输出视频路径
    """
    if not segments:
        print("没有找到垂直线段，跳过视频处理")
        return None
    
    # 构建AVI文件路径
    csv_dir = os.path.dirname(csv_file_path)
    csv_name = os.path.splitext(os.path.basename(csv_file_path))[0]
    avi_file_path = os.path.join(csv_dir, csv_name + '.avi')
    
    # 检查AVI文件是否存在
    if not os.path.exists(avi_file_path):
        print(f"未找到对应的AVI文件: {avi_file_path}")
        return None
    
    print(f"找到AVI文件: {avi_file_path}")
    
    # 构建输出MP4文件路径（保存到save_dir下）
    output_video_path = os.path.join(save_dir, csv_name + '_marked.mp4')
    
    # 处理视频
    success = mark_segments_on_video(avi_file_path, output_video_path, segments)
    
    if success:
        print(f"标记视频已保存: {output_video_path}")
        return output_video_path
    else:
        print("视频处理失败")
        return None


def mark_segments_on_video(input_video_path, output_video_path, segments):
    """
    在视频上标记垂直线段
    
    参数:
    input_video_path: 输入视频路径
    output_video_path: 输出视频路径
    segments: 垂直线段列表
    
    返回:
    bool: 处理是否成功
    """
    try:
        # 打开输入视频
        cap = cv2.VideoCapture(input_video_path)
        
        if not cap.isOpened():
            print(f"无法打开视频文件: {input_video_path}")
            return False
        
        # 获取视频属性
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"视频信息: {width}x{height}, {fps}fps, {total_frames}帧")
        
        # 设置输出视频编码器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print("无法创建输出视频文件")
            cap.release()
            return False
        
        # 预处理线段信息：为每帧创建需要绘制的标记列表
        frame_markers = {}
        for segment in segments:
            start_frame = segment['start_row']
            end_frame = segment['end_row']
            center_x = int(segment['center_point'][0])
            center_y = int(segment['center_point'][1])
            
            # 确保坐标在视频范围内
            center_x = max(5, min(width - 5, center_x))
            center_y = max(5, min(height - 5, center_y))
            
            for frame_num in range(start_frame, min(end_frame + 1, total_frames)):
                if frame_num not in frame_markers:
                    frame_markers[frame_num] = []
                frame_markers[frame_num].append((center_x, center_y))
        
        print(f"需要标记 {len(frame_markers)} 帧")
        
        # 处理每一帧
        frame_count = 0
        process_start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 在当前帧上绘制标记
            if frame_count in frame_markers:
                for center_x, center_y in frame_markers[frame_count]:
                    # 绘制空心红色圆圈
                    cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), 2)
                    
                    # 可选：绘制十字准星
                    cv2.line(frame, (center_x - 3, center_y), (center_x + 3, center_y), (0, 0, 255), 1)
                    cv2.line(frame, (center_x, center_y - 3), (center_x, center_y + 3), (0, 0, 255), 1)
            
            # 写入输出视频
            out.write(frame)
            frame_count += 1
            
            # 显示进度
            if frame_count % 1000 == 0 or frame_count == total_frames:
                elapsed_time = time.time() - process_start_time
                progress = (frame_count / total_frames) * 100
                print(f"处理进度: {frame_count}/{total_frames} ({progress:.1f}%), 耗时: {elapsed_time:.1f}秒")
        
        # 释放资源
        cap.release()
        out.release()
        
        total_time = time.time() - process_start_time
        print(f"视频处理完成，总耗时: {total_time:.1f}秒")
        
        return True
        
    except Exception as e:
        print(f"视频处理出错: {e}")
        return False


def create_marked_video_with_preview(csv_file_path, segments, save_dir, preview_frames=10):
    """
    创建标记视频并生成预览图
    
    参数:
    csv_file_path: CSV文件路径
    segments: 垂直线段列表
    save_dir: 保存目录
    preview_frames: 预览帧数量
    
    返回:
    tuple: (output_video_path, preview_images_info)
    """
    if not segments:
        print("没有找到垂直线段，跳过视频处理")
        return None, []
    
    # 使用传入的保存目录
    csv_name = os.path.splitext(os.path.basename(csv_file_path))[0]
    csv_dir = os.path.dirname(csv_file_path)
    
    # 找到视频文件
    avi_file_path = os.path.join(csv_dir, csv_name + '.avi')
    
    if not os.path.exists(avi_file_path):
        print(f"未找到对应的AVI文件: {avi_file_path}")
        return None, []
    
    # 创建标记视频（保存到save_dir下）
    output_video_path = os.path.join(save_dir, csv_name + '_marked.mp4')
    success = mark_segments_on_video(avi_file_path, output_video_path, segments)
    
    if not success:
        return None, []
    
    # 生成预览图
    preview_info = generate_preview_images(avi_file_path, segments, preview_frames)
    
    return output_video_path, preview_info


def generate_preview_images(video_path, segments, num_preview=5):
    """
    生成带标记的预览图像
    
    参数:
    video_path: 视频文件路径
    segments: 垂直线段列表
    num_preview: 预览图数量
    
    返回:
    list: 预览图信息列表
    """
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # 选择要预览的帧
        preview_frames = []
        for segment in segments[:num_preview]:  # 只取前几个线段
            mid_frame = (segment['start_row'] + segment['end_row']) // 2
            preview_frames.append((mid_frame, segment))
        
        preview_info = []
        
        for frame_num, segment in preview_frames:
            # 跳转到指定帧
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            
            if ret:
                # 绘制标记
                center_x = int(segment['center_point'][0])
                center_y = int(segment['center_point'][1])
                
                # 确保坐标在范围内
                center_x = max(5, min(width - 5, center_x))
                center_y = max(5, min(height - 5, center_y))
                
                # 绘制标记
                cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), 2)
                cv2.line(frame, (center_x - 3, center_y), (center_x + 3, center_y), (0, 0, 255), 1)
                cv2.line(frame, (center_x, center_y - 3), (center_x, center_y + 3), (0, 0, 255), 1)
                
                # 添加文字说明
                text = f"Frame {frame_num}, Segment {len(preview_info)+1}"
                cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                preview_info.append({
                    'frame_number': frame_num,
                    'segment': segment,
                    'image': frame.copy()
                })
        
        cap.release()
        return preview_info
        
    except Exception as e:
        print(f"生成预览图出错: {e}")
        return []


def process_sleep_monitor(csv_file_path, save_video=False, min_length=3000, max_xy_error=20, max_gap=30, preview_frames=5):
    """
    完整的睡眠监控处理函数：分析垂直线段并可选择性地生成标记视频
    
    参数:
    csv_file_path: CSV文件路径
    save_video: 是否保存标记视频，默认False
    min_length: 最小线段长度（Z方向），默认3000
    max_xy_error: (x,y)坐标允许的最大误差，默认20
    max_gap: 允许的最大断裂距离，默认30
    preview_frames: 预览帧数量，默认5
    
    返回:
    dict: 包含处理结果的字典
        {
            'segments': 找到的垂直线段列表,
            'save_dir': 保存目录路径,
            'segments_csv_path': segments CSV文件路径,
            'video_path': 标记视频路径 (如果save_video=True),
            'preview_info': 预览信息 (如果save_video=True)
        }
    """
    print(f"开始处理文件: {csv_file_path}")
    
    # 检查文件是否存在
    if not os.path.exists(csv_file_path):
        print(f"错误: 文件 {csv_file_path} 不存在")
        return None
    
    # 获取文件大小以选择最适合的算法
    file_size = os.path.getsize(csv_file_path) / (1024 * 1024)  # MB
    print(f"文件大小: {file_size:.2f} MB")
    
    print("正在分析垂直线段...")
    
    # 根据文件大小选择算法
    if file_size > 100:  # 大于100MB使用超高速版本
        print("使用超高速算法（适合大文件）...")
        segments = find_vertical_segments_ultra_fast(
            csv_file_path, 
            min_length=min_length,
            max_xy_error=max_xy_error,
            max_gap=max_gap
        )
    else:  # 小文件使用优化版本
        print("使用优化算法...")
        segments = find_vertical_segments_fast(
            csv_file_path, 
            min_length=min_length,
            max_xy_error=max_xy_error,
            max_gap=max_gap
        )
    
    # 初始化返回结果
    result = {
        'segments': segments,
        'save_dir': None,
        'segments_csv_path': None,
        'video_path': None,
        'preview_info': []
    }
    
    if not segments:
        print("没有找到符合条件的垂直线段")
        return result
    
    print(f"找到 {len(segments)} 个符合条件的垂直线段")
    
    # 首先创建保存目录
    save_dir = create_save_directory(csv_file_path)
    result['save_dir'] = save_dir
    
    # 打印线段信息
    for i, segment in enumerate(segments):
        center = segment['center_point']
        print(f"线段 {i+1}:")
        print(f"  中心点: ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})")
        print(f"  起始行: {segment['start_row']} -> 终止行: {segment['end_row']}")
        print(f"  长度: {segment['length']}, 点数: {segment['point_count']}")
    
    # 保存segments到CSV文件
    segments_csv_path = save_segments_to_csv(csv_file_path, segments, save_dir)
    result['segments_csv_path'] = segments_csv_path
    
    if segments_csv_path:
        print(f"✅ Segments数据已保存: {segments_csv_path}")
    
    # 可选的视频处理
    if save_video:
        print("\n开始处理视频文件...")
        output_video_path, preview_info = create_marked_video_with_preview(
            csv_file_path, segments, save_dir, preview_frames=preview_frames
        )
        
        result['video_path'] = output_video_path
        result['preview_info'] = preview_info
        
        if output_video_path:
            print(f"✅ 标记视频已创建: {output_video_path}")
            
            # 显示预览信息
            if preview_info:
                print(f"生成了 {len(preview_info)} 个预览帧")
                for i, info in enumerate(preview_info):
                    frame_num = info['frame_number']
                    segment = info['segment']
                    print(f"  预览 {i+1}: 帧 {frame_num}, 中心点 ({segment['center_point'][0]:.1f}, {segment['center_point'][1]:.1f})")
        else:
            print("视频处理失败或未找到对应的AVI文件")
    else:
        print("跳过视频处理（save_video=False）")
    
    print(f"\n处理完成! 结果保存在: {save_dir}")
    return result


def main():
    """
    主函数示例 - 使用新的整合函数
    """
    # 请修改为您的CSV文件路径
    csv_file_path = r"Z:\Records\20250809\Ch1_192.168.1.21\20250810121220683.csv"
    
    # 使用整合函数处理，默认不保存视频
    result = process_sleep_monitor(
        csv_file_path=csv_file_path,
        save_video=True,  # 设置为True来生成视频，False则只保存segments
        min_length=3000,
        max_xy_error=20,
        max_gap=30,
        preview_frames=5
    )
    
    if result and result['segments']:
        segments = result['segments']
        print(f"\n=== 处理结果摘要 ===")
        print(f"找到线段数量: {len(segments)}")
        print(f"保存目录: {result['save_dir']}")
        print(f"Segments CSV: {result['segments_csv_path']}")
        
        if result['video_path']:
            print(f"标记视频: {result['video_path']}")
            print(f"预览帧数: {len(result['preview_info'])}")
        
        # 可视化结果（对于大数据集，只显示前10个线段）
        if len(segments) > 10:
            print("数据量较大，只可视化前10个线段...")
            visualize_segments = segments[:10]
        else:
            visualize_segments = segments
            
        # 取消注释下面的行来显示3D可视化
        # visualize_point_cloud_and_segments(csv_file_path, visualize_segments)
        
        return segments, result['video_path']
    else:
        print("处理失败或未找到垂直线段")
        return [], None


def save_segments_only(csv_file_path, segments=None):
    """
    只保存segments数据，不处理视频
    
    参数:
    csv_file_path: CSV文件路径
    segments: 线段数据（如果为None则重新计算）
    
    返回:
    tuple: (segments_csv_path, save_dir)
    """
    if segments is None:
        print("重新计算垂直线段...")
        # 根据文件大小选择算法
        file_size = os.path.getsize(csv_file_path) / (1024 * 1024)
        if file_size > 100:
            segments = find_vertical_segments_ultra_fast(csv_file_path)
        else:
            segments = find_vertical_segments_fast(csv_file_path)
    
    if not segments:
        print("没有找到垂直线段")
        return None, None
    
    # 创建保存目录
    save_dir = create_save_directory(csv_file_path)
    
    # 保存segments到CSV文件
    segments_csv_path = save_segments_to_csv(csv_file_path, segments, save_dir)
    if segments_csv_path:
        print(f"✅ Segments数据已保存: {segments_csv_path}")
    
    return segments_csv_path, save_dir


def process_video_only(csv_file_path, segments=None):
    """
    只处理视频文件（如果已经有线段数据）
    
    参数:
    csv_file_path: CSV文件路径
    segments: 线段数据（如果为None则重新计算）
    
    返回:
    tuple: (output_video_path, save_dir)
    """
    if segments is None:
        print("重新计算垂直线段...")
        # 根据文件大小选择算法
        file_size = os.path.getsize(csv_file_path) / (1024 * 1024)
        if file_size > 100:
            segments = find_vertical_segments_ultra_fast(csv_file_path)
        else:
            segments = find_vertical_segments_fast(csv_file_path)
    
    if not segments:
        print("没有找到垂直线段")
        return None, None
    
    # 创建保存目录
    save_dir = create_save_directory(csv_file_path)
    
    # 保存segments到CSV文件
    segments_csv_path = save_segments_to_csv(csv_file_path, segments, save_dir)
    if segments_csv_path:
        print(f"✅ Segments数据已保存: {segments_csv_path}")
    
    # 处理视频
    output_video_path = find_and_process_video(csv_file_path, segments, save_dir)
    
    return output_video_path, save_dir


def benchmark_algorithms(csv_file_path):
    """
    性能基准测试：比较不同算法的速度
    """
    print("开始性能基准测试...")
    print("=" * 50)
    
    # 测试优化版本
    print("测试优化版本:")
    start_time = time.time()
    segments_fast = find_vertical_segments_fast(csv_file_path)
    fast_time = time.time() - start_time
    print(f"优化版本耗时: {fast_time:.2f}秒，找到{len(segments_fast)}个线段")
    
    print("-" * 30)
    
    # 测试超高速版本
    print("测试超高速版本:")
    start_time = time.time()
    segments_ultra = find_vertical_segments_ultra_fast(csv_file_path)
    ultra_time = time.time() - start_time
    print(f"超高速版本耗时: {ultra_time:.2f}秒，找到{len(segments_ultra)}个线段")
    
    print("-" * 30)
    
    # 测试原始版本（如果文件不太大）
    file_size = os.path.getsize(csv_file_path) / (1024 * 1024)
    if file_size < 50:  # 只有小于50MB时才测试原始版本
        print("测试原始版本:")
        start_time = time.time()
        segments_original = find_vertical_segments_original(csv_file_path)
        original_time = time.time() - start_time
        print(f"原始版本耗时: {original_time:.2f}秒，找到{len(segments_original)}个线段")
        
        print("=" * 50)
        print("性能对比:")
        print(f"原始版本: {original_time:.2f}秒")
        print(f"优化版本: {fast_time:.2f}秒 (提速 {original_time/fast_time:.1f}x)")
        print(f"超高速版本: {ultra_time:.2f}秒 (提速 {original_time/ultra_time:.1f}x)")
    else:
        print("文件过大，跳过原始版本测试")
        print("=" * 50)
        print("性能对比:")
        print(f"优化版本: {fast_time:.2f}秒")
        print(f"超高速版本: {ultra_time:.2f}秒 (提速 {fast_time/ultra_time:.1f}x)")
    
    return segments_fast, segments_ultra


if __name__ == "__main__":
    # 示例1: 只保存segments数据，不生成视频（推荐用法）
    # result = process_sleep_monitor(
    #     csv_file_path=r"your_file_path.csv",
    #     save_video=False  # 默认值，不生成视频
    # )
    
    # 示例2: 保存segments并生成标记视频
    # result = process_sleep_monitor(
    #     csv_file_path=r"your_file_path.csv",
    #     save_video=True,
    #     min_length=3000,
    #     max_xy_error=20,
    #     max_gap=30,
    #     preview_frames=5
    # )
    
    # 示例3: 自定义参数
    # result = process_sleep_monitor(
    #     csv_file_path=r"your_file_path.csv",
    #     save_video=True,
    #     min_length=2000,   # 更短的最小长度
    #     max_xy_error=15,   # 更严格的坐标误差
    #     max_gap=20,        # 更小的断裂距离
    #     preview_frames=10  # 更多预览帧
    # )
    
    # 运行主函数示例
    main()