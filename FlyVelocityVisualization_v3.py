#v3：不保存视频，也不显示视频。多线程处理数据。
import numpy as np
import re
import cv2
import os
import ffmpeg
import time
import argparse
import glob
import concurrent.futures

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

def find_min_distance_pairs(coords1, coords2):
    """找出两帧之间点的最短距离匹配对"""
    pairs = []
    
    # 对coords2中的每个点
    for i in range(0, len(coords2), 2):
        x2, y2 = coords2[i], coords2[i+1]
        min_dist = float('inf')
        best_match = None
        
        # 寻找在coords1中的最近点
        for j in range(0, len(coords1), 2):
            x1, y1 = coords1[j], coords1[j+1]
            dist = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            if dist < min_dist:
                min_dist = dist
                best_match = (x1, y1)
        
        # 如果找到的最短距离小于阈值，记录这对点
        if 5< min_dist < 50:
            pairs.append(((best_match[0], best_match[1]), (x2, y2)))
    
    return pairs

def process_csv(csv_path):
    """处理单个CSV文件并计算距离"""
    # 读取CSV数据
    vectors = read_csv_to_vectors(csv_path)
    
    # 创建pro_video文件夹（如果不存在）
    csv_dir = os.path.dirname(csv_path)
    pro_video_dir = os.path.join(csv_dir, 'pro_video')
    os.makedirs(pro_video_dir, exist_ok=True)
    
    # 创建距离CSV文件的路径
    csv_name = os.path.basename(csv_path)
    dist_csv_path = os.path.join(pro_video_dir, f"{csv_name}")
    
    frame_idx = 0
    prev_coords = None
    total_distance_sum = 0
    
    # 清空或创建新的距离CSV文件
    with open(dist_csv_path, 'w') as f:
        pass  # 创建空文件，不添加表头
    
    # 处理每一帧的数据
    for coords in vectors:
        frame_distance_sum = 0
        
        # 从第二帧开始计算距离
        if prev_coords is not None:
            pairs = find_min_distance_pairs(prev_coords, coords)
            for pair in pairs:
                pt1, pt2 = pair
                dist = np.sqrt((pt2[0]-pt1[0])**2 + (pt2[1]-pt1[1])**2)
                frame_distance_sum += dist
            
            # 累加到总距离
            total_distance_sum += frame_distance_sum
            
            # 将当前帧的距离和写入CSV文件
            with open(dist_csv_path, 'a') as f:
                f.write(f"{frame_distance_sum}\n")
        
        prev_coords = coords
        frame_idx += 1
    
    # 打印处理结果
    print(f"\n处理完成：{csv_path}")
    print(f"总帧数: {frame_idx}")
    print(f"总距离: {total_distance_sum:.2f}")

if __name__ == "__main__":
    # Create argument parser
    parser = argparse.ArgumentParser(description='Process CSV files for fly tracking analysis')
    parser.add_argument('folder_path', type=str, help='Path to the folder containing XLSX and CSV files')
    
    # Parse arguments
    args = parser.parse_args()
    
    # 递归获取文件夹及其子文件夹中所有的xlsx文件
    xlsx_files = glob.glob(os.path.join(args.folder_path, "**/*.xlsx"), recursive=True)
    
    # 创建线程池执行器
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        # 为每个xlsx文件创建处理任务
        futures = []
        for xlsx_file in xlsx_files:
            # 构造对应的csv文件路径
            csv_file = os.path.splitext(xlsx_file)[0] + '.csv'
            
            # 检查对应的csv文件是否存在
            if os.path.exists(csv_file):
                print(f"\n添加处理任务: {os.path.basename(xlsx_file)} -> {os.path.basename(csv_file)}")
                future = executor.submit(process_csv, csv_file)
                futures.append(future)
            else:
                print(f"警告：未找到对应的CSV文件: {csv_file}")
        
        # 等待所有任务完成
        concurrent.futures.wait(futures) 