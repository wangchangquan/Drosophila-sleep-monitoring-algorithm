import numpy as np
import re
import os


def read_csv_to_vectors(file_path):
    """
    读取CSV文件，将每行数据转换为向量并存储在列表中
    
    参数:
    file_path (str): CSV文件的路径
    
    返回:
    list: 包含每行数据向量的列表
    """
    # 存储行向量的列表
    row_vectors = []
    
    # 打开并读取文件
    with open(file_path, 'r') as file:
        for line in file:
            # 使用正则表达式同时分割逗号和空格
            row = re.split(r'[,\s]+', line.strip())
            
            # 去除可能的引号
            row = [x.strip('"') for x in row]
            
            # 将字符串转换为浮点数（如果需要）
            try:
                row = [float(x) for x in row if x]  # 排除空字符串
            except ValueError:
                # 如果第一行是标题，可以跳过转换
                pass
            
            # 将行向量添加到列表中
            row_vectors.append(row)
    # 转换为NumPy数组（如果需要）
    #vectors_array = np.array(row_vectors, dtype=object)
    
    return row_vectors

def calc_min_distances_sum(coords1, coords2):
    """
    计算两行坐标点之间的最小距离和，使用索引直接访问坐标
    
    参数:
    coords1: 第一行坐标数据列表
    coords2: 第二行坐标数据列表
    
    返回:
    float: 所有最小距离的总和
    """
    min_distances_sum = 0
    
    # 对coords2中的每个点（使用索引）
    for i in range(0, len(coords2), 2):
        x2, y2 = coords2[i], coords2[i+1]
        
        # 计算到coords1中所有点的距离，取最小值
        min_dist = float('inf')
        for j in range(0, len(coords1), 2):
            x1, y1 = coords1[j], coords1[j+1]
            dist = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            min_dist = min(min_dist, dist)
            
        if 3<min_dist < 50:
            min_distances_sum += min_dist
        
    return min_distances_sum

def calc_total_distances(vectors):
    """
    计算所有相邻行之间的最小距离和的总和
    
    参数:
    vectors: 包含所有行数据的列表
    
    返回:
    float: 所有相邻行之间最小距离和的总和
    """
    total_sum = 0
    
    # 从第二行开始，计算每一行与前一行之间的最小距离和
    for i in range(1, len(vectors)):
        dist = calc_min_distances_sum(vectors[i-1], vectors[i])
        total_sum += dist
        
    return total_sum

def calc_total_distances(vectors,file_path):
    """
    计算所有相邻行之间的最小距离和的总和
    
    参数:
    vectors: 包含所有行数据的列表
    
    返回:
    float: 所有相邻行之间最小距离和的总和
    """
    # 创建pro_video文件夹（如果不存在）
    csv_dir = os.path.dirname(file_path)
    pro_video_dir = os.path.join(csv_dir, 'pro')
    os.makedirs(pro_video_dir, exist_ok=True)
    
    # 创建距离CSV文件的路径
    csv_name = os.path.basename(file_path)
    dist_csv_path = os.path.join(pro_video_dir, f"{csv_name}")
    
    frame_idx = 0
    
    
    # 清空或创建新的距离CSV文件
    with open(dist_csv_path, 'w') as f:
        pass  # 创建空文件，不添加表头

    total_sum = 0
    
    # 从第二行开始，计算每一行与前一行之间的最小距离和
    for i in range(1, len(vectors)):
        dist = calc_min_distances_sum(vectors[i-1], vectors[i])
        total_sum += dist
        # 将当前帧的距离和写入CSV文件
        with open(dist_csv_path, 'a') as f:
            f.write(f"{dist}\n")
        frame_idx =frame_idx +1
        
    return total_sum

def calc_csv(file_path):
    vectors = read_csv_to_vectors(file_path)
    total_dist = calc_total_distances(vectors,file_path)
    return total_dist


# 测试代码
if __name__ == "__main__":
    file_path = r'D:\工作\果蝇追踪\velocity\20240902_112203-1.csv'
    vectors = read_csv_to_vectors(file_path)
    
    # 计算所有相邻行之间的最小距离和的总和
    total_dist = calc_total_distances(vectors)
    print("总距离和:", total_dist)
    
    # 如果需要，也可以打印每对相邻行之间的距离
    '''
    print("\n每对相邻行之间的距离:")
    for i in range(1, len(vectors)):
        dist = calc_min_distances_sum(vectors[i-1], vectors[i])
        print(f"第{i-1}行和第{i}行之间的距离: {dist}")
    '''


