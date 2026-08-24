# 可以作为正式版本使用
#v3：（1）参数可以在指令中输入。方便外部程序调用。  （2）自动判断是否执行融合程序。
#v4: （1） 增加路程的计算
#v5:适合新的计算机
#v6: cv2读取视频总是出错，改为ffmpeg的方式读取
#v7: 模型改为tensorrt，int8，加快推理速度
#v8: 由读取图片处理，改为直接处理视频。实际上就没有使用ffmpeg了。
#v9-1：将每个小格的坐标分割出来，处理顺序也做调整，首先获得检测结果，在做其他的处理。
#v9-2：增加判断，如果csv文件存在且有内容，则直接读取csv文件，不再进行YOLO检测。增加热力图比例的计算。
import torch
import gc  # 垃圾回收模块，用于释放内存
# 开启PyTorch显存碎片优化（核心）
torch.backends.cuda.expandable_segments = True

import cv2
# 设置日志级别
# cv2.setLogLevel(0) # 或者使用 cv2.CAP_PROP_HW_DEVICE
import csv
import numpy as np
from ultralytics import YOLO
import os
from scipy.io import savemat

from scipy.signal import convolve2d
from skimage.measure import label, regionprops
import glob
from multiprocessing import Pool
import argparse
import sys
import io
from contextlib import redirect_stderr
import re
import pandas as pd

from FlyVelocity import calc_csv
import time
import subprocess
import ffmpeg
from DetectHole_Sleep import pro_segment
from hotmap import process_hotmap
from FastVelocity import process_csv_tracking

def get_frame_count_ffprobe(video_path):
    
    try:
        probe = ffmpeg.probe(video_path)
        video_stream = next((stream for stream in probe['streams'] if stream['codec_type'] == 'video'), None)
        if video_stream is None:
            print('No video stream found!')
            return
        fps = int(video_stream['r_frame_rate'].split('/')[0])/int(video_stream['r_frame_rate'].split('/')[1])
        duration = float(video_stream['duration'])
        output = int(fps*duration)
        return output
    except:
        return None

def cout_fly(hot_mat, N=5, th=100):
    """
    对输入矩阵 hot_mat 进行处理，统计符合条件的点的个数和坐标。

    Args:
        hot_mat (np.ndarray): 输入矩阵。
        N (int, optional): 滤波和分块大小. Defaults to 5.
        th (int, optional): 阈值. Defaults to 250.

    Returns:
        tuple: 包含三个元素的元组：
            - d_value (int): 符合条件的点的个数。
            - x (np.ndarray): 符合条件的点的 x 坐标。
            - y (np.ndarray): 符合条件的点的 y 坐标。
    """

    # 1. 均值滤波
    kernel = np.ones((N, N)) / (N**2)
    ave_hot = convolve2d(hot_mat, kernel, mode='same', boundary='symm')
    #print('hot max:',hot_mat.max())
    #print('ave max:',ave_hot.max())
    # 2. 阈值处理
    sum_hot = ave_hot * (N**2)
    #print('sum max:',sum_hot.max())
    mask = sum_hot > th

    # 3. 标记连通区域
    labeled_img = label(mask)

    # 4. 计算质心
    regions = regionprops(labeled_img)
    centroids = np.array([prop.centroid for prop in regions])

    # 5. 返回质心坐标
    if len(centroids) > 0:
        x = centroids[:, 1]
        y = centroids[:, 0]
        return len(x) , x, y
    else:
        return 0, [] , []

def process_video(video_path, save_video_path=None):
    
    '''
    npy_path = video_path.rsplit('.', 1)[0] + '.npz'
    
    if os.path.exists(npy_path):
        print(f"视频已处理过，跳过: {npy_path},{video_path}")
        return
    '''
    print(f"处理视频: {video_path}")
    #yolo = YOLO('D:/fly/y11train4/weights/best.engine')
    yolo = YOLO('D:/fly/y11train4/weights/best_half16.engine', task='detect')
    # 获取视频信息
    probe = ffmpeg.probe(video_path)
    video_info = next(s for s in probe['streams'] if s['codec_type'] == 'video')
    frame_width = int(video_info['width'])
    frame_height = int(video_info['height'])
    total_frames = int(float(video_info['duration']) * float(video_info['r_frame_rate'].split('/')[0]) / float(video_info['r_frame_rate'].split('/')[1]))
    
    print('total frames:', total_frames)
    save_index = total_frames//2
    frame_count = 0
    start_time = time.time()
    
    hot_mat = np.zeros((frame_height, frame_width), dtype=float)
    
    base_path, video_name = os.path.split(video_path)
    #print(f'base_path:{base_path},video_name:{video_name}')
    video_name = os.path.splitext(video_name)[0]
    csv_file_path = os.path.join(base_path, f'{video_name}.csv')
    npy_file_path = os.path.join(base_path, f'{video_name}.npz')
    mat_file_path = os.path.join(base_path, f'{video_name}.mat')
    img_file_path = os.path.join(base_path, f'{video_name}.jpg')
    #print(img_file_path)
    result_path = os.path.join(base_path, f'{video_name}.xlsx')
    
    
    if save_video_path:
        out = cv2.VideoWriter(save_video_path, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (frame_width, frame_height))
    
    # 初始化用于存储检测数量的列表
    detection_counts = []
    #inference_times = []
    saved_frame = None
    
    # Check if CSV file already exists and has content
    if os.path.exists(csv_file_path) and os.path.getsize(csv_file_path) > 0:
        print(f"CSV文件已存在，从文件读取检测结果: {csv_file_path}")
        
        # Read existing CSV file and process
        with open(csv_file_path, 'r') as csvfile:
            csv_reader = csv.reader(csvfile)
            
            # Process existing detection data
            for frame_idx, row in enumerate(csv_reader):
                if row and row[0].strip():  # Check if row has content
                    x_y_centers = row[0].split(' ')
                    detection_count = 0
                    
                    for center_str in x_y_centers:
                        if ',' in center_str:
                            x_center, y_center = map(int, center_str.split(','))
                            if 0 <= x_center < frame_width and 0 <= y_center < frame_height:
                                hot_mat[y_center, x_center] += 1
                                detection_count += 1
                    
                    # Collect detection counts for statistics
                    if frame_idx % (total_frames // 100) == 0:
                        detection_counts.append(detection_count)
                
                frame_count += 1
        
    else:
        # 使用YOLO直接处理视频
        with open(csv_file_path, 'w', newline='') as csvfile:
            csv_writer = csv.writer(csvfile)
            
            results = yolo.predict(
                source=video_path,
                imgsz=3072,  # 修改为TensorRT支持的最大尺寸
                conf=0.3,
                verbose=False,
                stream=True,
                save=save_video_path is not None
            )
            
            for frame_idx, result in enumerate(results):
                frame = result.orig_img
                detections = result.boxes.xywh.cpu().numpy()
                
                x_y_centers = []
                for detection in detections:
                    x_center, y_center, w, h = detection
                    x_center, y_center = int(x_center), int(y_center)
                    x_y_centers.append(f"{x_center},{y_center}")
                    if 0 <= x_center < frame_width and 0 <= y_center < frame_height:
                        hot_mat[y_center, x_center] += 1
                
                csv_writer.writerow([' '.join(x_y_centers)])
                
                if frame_idx == save_index:
                    saved_frame = frame.copy()
                    cv2.imwrite(img_file_path, saved_frame)
                
                # 根据采样间隔收集检测数量
                if frame_idx % (total_frames // 100) == 0:
                    detection_counts.append(detections.shape[0])
                
                frame_count += 1
                if frame_count % 30 == 0:
                    elapsed_time = time.time() - start_time
                    fps = frame_count / elapsed_time
                    print(f"\rProcessing FPS: {fps:.2f}", end="")
                
                # ========== 优化：每100帧释放一次显存（减少中断） ==========
                if frame_idx % 100 == 0:  # 每100帧释放一次，可根据需求调整（50/200）
                    del detections, x_y_centers  # 删除大变量
                    torch.cuda.empty_cache()     # 清空CUDA缓存
                    gc.collect()                 # 垃圾回收
                else:
                    # 非释放帧仅删除变量，不调用耗时的缓存清理
                    del detections, x_y_centers
            # （循环结束后，单个视频处理完成时再彻底释放一次）
            del result, frame
            torch.cuda.empty_cache()
            gc.collect()

    # 计算检测数量的众数作为all_num
    if detection_counts:
        values, counts = np.unique(detection_counts, return_counts=True)
        all_num = values[np.argmax(counts)]
        print(f"\n检测到的果蝇数量众数: {all_num}")
        print(f"采样帧数: {len(detection_counts)}")
    else:
        print("\n未能收集到有效的检测数据")
        all_num = 0

    dv,x,y = cout_fly(hot_mat,th=int(0.8*total_frames))
    print(f'死亡果蝇个数{dv}')
    print(f'总果蝇个数{all_num}')
    
    print('处理完成，结果已保存。')

    if not os.path.exists(img_file_path):
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_POS_FRAMES, save_index)
            ret, frame = cap.read()
            if ret:
                cv2.imwrite(img_file_path, frame)
                saved_frame = frame
            cap.release()
    
    # 如果saved_frame仍然为空（例如文件存在但内存中没有），尝试读取
    if saved_frame is None and os.path.exists(img_file_path):
        saved_frame = cv2.imread(img_file_path)

    if saved_frame is not None:
        for i in range(len(x)):
            cv2.circle(saved_frame, (int(x[i]), int(y[i])), 15, (0, 255, 0), 2)  # 绿色空心圆，粗细为 2
        # 在图像左上角显示点的个数
        cv2.putText(saved_frame, f"dead:{dv}", (500, 100), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
        cv2.putText(saved_frame, f"all:{all_num}", (500, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
    
    # 计算所有相邻行之间的最小距离和的总和
    #total_dist = calc_csv(csv_file_path)
    if dv is None :
        dv = 0
    #ave_dist = 0.0051*round(total_dist/(int(all_num)-int(dv)),2)
    print(img_file_path)
    if os.path.exists(img_file_path):
        ave_dist,cell_centers,radius = pro_segment(img_file_path)
    else:
        print("Error: 无法进行pro_segment，图像文件不存在且无法生成")
        ave_dist, cell_centers, radius = 0, [], 0
    
    # Format ave_dist to 2 decimal places
    ave_dist = round(ave_dist, 2)
    
    np.savez(npy_file_path, hot_mat=hot_mat, x=x, y=y,all_num = all_num,dv=dv,
             cell_centers=cell_centers, radius=radius)
    savemat(mat_file_path, {'hot_mat': hot_mat, 'x': x, 'y': y,'dv':dv})

    print("平均运动距离(cm):", ave_dist)
    cv2.putText(saved_frame, f"ave_dist(cm):{ave_dist}", (500, 300), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
    cv2.imwrite(img_file_path, saved_frame)

    # 创建一个字典，将变量名称和对应值映射
    data = {
        'all number': [all_num],
        'dead number': [dv],
        'activate ave dist':[ave_dist]
    }

    # 将字典转换为 DataFrame
    df = pd.DataFrame(data)
    #process_hotmap(npy_file_path)
    # 将 DataFrame 写入到 Excel 文件
    df.to_excel(result_path, index=False)
    process_hotmap(npy_file_path)
    
    sleep_base = os.path.join(base_path, 'sleep')
    pro_dir = os.path.join(base_path, f'{video_name}_pro_video')
    Path_dir = os.path.join(sleep_base, f'{video_name}_Path')
    
    # 搜索pro_dir下所有的csv文件并处理
    if os.path.exists(pro_dir):
        # 确保Path_dir目录存在
        if not os.path.exists(Path_dir):
            os.makedirs(Path_dir)
        
        # 搜索pro_dir下所有的csv文件
        csv_files = glob.glob(os.path.join(pro_dir, "**", "*.csv"), recursive=True)
        
        if csv_files:
            print(f"在 {pro_dir} 中找到 {len(csv_files)} 个CSV文件")
            
            for csv_file in csv_files:
                try:
                    # 获取CSV文件的基本名称（不含路径和扩展名）
                    csv_basename = os.path.splitext(os.path.basename(csv_file))[0]
                    
                    # 构建输出文件路径（在Path_dir目录下的同名文件）
                    output_csv_path = os.path.join(Path_dir, f"{csv_basename}.csv")
                    
                    #print(f"处理CSV文件: {csv_file}")
                    #print(f"输出路径: {output_csv_path}")
                    
                    # 调用process_csv_tracking函数处理
                    success = process_csv_tracking(csv_file, output_csv_path)
                    
                    if success:
                        print(f"成功处理: {csv_file}")
                    else:
                        print(f"处理失败: {csv_file}")
                        
                except Exception as e:
                    print(f"处理CSV文件 {csv_file} 时发生错误: {e}")
            
            print(f"所有CSV文件处理完成，结果保存在: {Path_dir}")
        else:
            print(f"在 {pro_dir} 中未找到CSV文件")
    else:
        print(f"目录不存在: {pro_dir}")
    
    

def repro_result(video_path):

    # 创建视频捕获对象
    cap = cv2.VideoCapture(video_path)

    # 检查视频是否打开成功
    if not cap.isOpened():
        print("Error: Could not open video.")
        exit()
    # 获取视频总帧数
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print('total frames:',total_frames)
    save_index = total_frames//2

    npy_path = video_path.rsplit('.', 1)[0] + '.npz'
    data = np.load(npy_path)
    all_num = data['all_num']
    dv = data['dv']
    
    dv,x,y = cout_fly(data['hot_mat'],th=int(0.8*total_frames))
    print(f'死亡果蝇个数{dv}')
    all_num = all_num //(total_frames - save_index)
    #np.save(npy_path, hot_mat)
    print(f'总果蝇个数{all_num}')

    # 设置视频的当前位置（帧编号）
    cap.set(cv2.CAP_PROP_POS_FRAMES, save_index - 1)  # 帧编号从0开始

    # 读取指定帧
    ret, img = cap.read()
    #img_file_path= video_path.replace(".mp4", ".jpg")
    #img = cv2.imread(img_file_path)
    for i in range(len(x)):
        cv2.circle(img, (int(x[i]), int(y[i])), 15, (0, 255, 0), 2)  # 绿色空心圆，粗细为 2
    # 在图像左上角显示点的个数
    cv2.putText(img, f"dead:{dv}", (500, 100), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
    cv2.putText(img, f"all:{all_num}", (500, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
    # 计算所有相邻行之间的最小距离和的总和
    csv_file_path= video_path.replace(".mp4", ".csv")
    vectors = read_csv_to_vectors(csv_file_path)
    total_dist = calc_total_distances(vectors)
    if dv is None or len(dv) == 0:
        dv = 0
    ave_dist = 0.0051*round(total_dist/(int(all_num)-int(dv)),2)
    print("平均运动距离(cm):", ave_dist)
    cv2.putText(img, f"ave_dist(cm):{ave_dist}", (500, 300), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
    img_file_path= video_path.replace(".mp4", ".jpg")
    cv2.imwrite(img_file_path, img)

    # 创建一个字典，将变量名称和对应值映射
    data = {
        'all number': [all_num],
        'dead number': [dv],
        'all distance': [total_dist],
        'activate ave dist':[ave_dist]
    }

    # 将字典转换为 DataFrame
    df = pd.DataFrame(data)

    # 将 DataFrame 写入到 Excel 文件
    result_path=video_path.replace(".mp4", ".xlsx")
    df.to_excel(result_path, index=False)

def merge_result(npz_path1, npz_path2, offset = 0):
    """
    合并两个 npz 文件中的点集数据，找到距离小于 10 的点对。

    参数:
        npz_path1 (str): 第一个 npz 文件的路径。
        npz_path2 (str): 第二个 npz 文件的路径。

    返回值:
        tuple: 包含两个 numpy 数组的元组，分别表示 x3 和 y3。
    """

    # 加载 npz 文件
    all_num = 0
    data1 = np.load(npz_path1)
    data2 = np.load(npz_path2)

    # 提取点集数据
    x1 = data1['x'] - offset[0]  # 注意：假设 npz 文件中存储的数组名为 'x' 和 'y'
    y1 = data1['y'] - offset[1]
    x2 = data2['x']
    y2 = data2['y']
    all_num1 = data1['all_num']
    all_num2 = data1['all_num']
    # 初始化结果点集
    x3 = []
    y3 = []
    all_num = round((all_num1 + all_num2) / 2)
    if x1.size == 0 or x2.size == 0:
        return np.array(x3), np.array(y3),all_num 
    # 遍历点集 [x1, y1]
    for xt, yt in zip(x1, y1):
        # 计算当前点与点集 [x2, y2] 中每个点的距离
        distances = np.sqrt((x2 - xt)**2 + (y2 - yt)**2)

        # 查找距离小于阈值的点
        min_distance = np.min(distances)

        # 如果找到距离小于阈值的点，则保存当前点到结果点集
        if min_distance < 15:
            x3.append(xt)
            y3.append(yt)
            # 找到最小距离对应的索引
            min_index = np.argmin(distances)
            
            # 删除x2, y2中对应的元素
            x2 = np.delete(x2, min_index)
            y2 = np.delete(y2, min_index)
            if x2.size == 0:
                return np.array(x3), np.array(y3),all_num 


    
    return np.array(x3), np.array(y3),all_num  # 返回 numpy 数组

def find_circle_center(image, color='green'):
    """
    提取图像中指定颜色区域的最大圆心坐标，并绘制最小拟合圆。

    参数:
        image (numpy.ndarray): 输入图像矩阵。
        color (str): 要查找的颜色 ('green' 或 'red')。

    返回值:
        tuple: 圆心坐标 (x, y)，如果未找到圆则返回 None。
    """
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    if color == 'green':
        lower_bound = np.array([35, 43, 46])
        upper_bound = np.array([85, 255, 255])
    elif color == 'red':
        lower_bound1 = np.array([0, 100, 100])
        upper_bound1 = np.array([10, 255, 255])
        lower_bound2 = np.array([160, 100, 100])
        upper_bound2 = np.array([179, 255, 255])
        mask1 = cv2.inRange(hsv_image, lower_bound1, upper_bound1)
        mask2 = cv2.inRange(hsv_image, lower_bound2, upper_bound2)
        mask = mask1 | mask2
    else:
        raise ValueError("Invalid color. Use 'green' or 'red'.")

    if color == 'green':
        mask = cv2.inRange(hsv_image, lower_bound, upper_bound)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour = max(contours, key=cv2.contourArea, default=None)

    if largest_contour is not None:
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        center = (int(x), int(y))
        radius = int(radius)

        #cv2.circle(image, center, radius, (0, 255, 0), 2)  # 绿色空心圆，粗细为 2

        return center

    return None

def find_red_circle_center(image):
    """
    提取图像中红色区域的圆心坐标，并绘制最小拟合圆。

    参数:
        image (numpy.ndarray): 输入图像矩阵。

    返回值:
        tuple: 圆心坐标 (x, y)，如果未找到圆则返回 None。
    """

    # 1. 提取图像中的红色区域
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_red = np.array([0, 100, 100])
    upper_red = np.array([10, 255, 255])
    mask1 = cv2.inRange(hsv_image, lower_red, upper_red)

    lower_red = np.array([160, 100, 100])
    upper_red = np.array([179, 255, 255])
    mask2 = cv2.inRange(hsv_image, lower_red, upper_red)

    mask = mask1 | mask2

    # 2. 找到面积最大的连通域
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour = max(contours, key=cv2.contourArea, default=None)

    # 3. 对最大的连通域做最小包围圆拟合
    if largest_contour is not None:
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        center = (int(x), int(y))
        radius = int(radius)

        # 在图像上绘制圆形
        # cv2.circle(image, center, radius, (0, 255, 0), 2)  # 绿色空心圆，粗细为 2

        return center

    return None

def pro_result(video_folder):
    result_png = os.path.join(video_folder, "result.png")
    if os.path.exists(result_png):
        print("视频结果已经完成融合")
        return
    npz_paths = glob.glob(os.path.join(video_folder, "**", "*.npz"), recursive=True)
    if (not os.path.exists(result_png)) and len(npz_paths)==2 :
        # 创建 npz_paths 列表
        jpg_paths = []

        # 遍历 jpg_paths 列表，修改后缀名并添加到 npz_paths
        for npz_path in npz_paths:
            # 获取文件名（不含路径）
            file_name = os.path.basename(npz_path)
            # 修改后缀名
            jpg_file_name = os.path.splitext(file_name)[0] + ".jpg"
            # 构建完整路径
            jpg_path = os.path.join(video_folder, jpg_file_name)
            # 添加到 npz_paths 列表
            jpg_paths.append(jpg_path)

        center0 = find_circle_center(cv2.imread(jpg_paths[0]))
        print(f'center0:{center0}')
        center1 = find_circle_center(cv2.imread(jpg_paths[1]))
        print(f'center1:{center1}')
        offset = np.array(center0) - np.array(center1)
        print(f'offset : {offset}')
        x,y,all_num = merge_result(npz_paths[0], npz_paths[1],offset)
        #offset = center0 - center1
        
        img = cv2.imread(jpg_paths[1])
        for i in range(len(x)):
            cv2.circle(img, (int(x[i]), int(y[i])), 15, (0, 255, 0), 2)  # 绿色空心圆，粗细为 2
        cv2.circle(img, (int(center0[0]-offset[0]), int(center0[1]-offset[1])), 10, (0, 255, 255), 2)  
        cv2.circle(img, (int(center1[0]), int(center1[1])), 5, (255, 255, 0), 2)  
        
         # 加载 npz 文件
        data1 = np.load(npz_paths[0])
        data2 = np.load(npz_paths[1])
        for i in range(len(data1['x'])):
            cv2.circle(img, (int(data1['x'][i]-offset[0]), int(data1['y'][i]-offset[1])), 5, (0, 255, 255), 2)  
        for i in range(len(data2['x'])):
            cv2.circle(img, (int(data2['x'][i]), int(data2['y'][i])), 5, (255, 255, 0), 2)  
        
        # 计算点的个数
        num_points = len(x)
        print(f'融合之后的死亡果蝇数：{num_points}')
        # 在图像左上角显示点的个数
        cv2.putText(img, f"dead:{num_points}", (500, 100), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
        cv2.putText(img, f"all:{all_num}", (500, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
        # 保存图像
        cv2.imwrite(result_png, img)
        # 保存点集数据到 npz 文件
        np.savez(os.path.join(video_folder, 'result.npz'), x=x, y=y)
    else:
        print(f"文件夹{video_folder}中视频，未完全处理完。结果不融合")

def pro_result_num(video_folder,num_npz=4):
    result_png = os.path.join(video_folder, "result.png")
    if os.path.exists(result_png):
        print("视频结果已经完成融合")
        return
    npz_paths = glob.glob(os.path.join(video_folder, "**", "*.npz"), recursive=True)
    print(len(npz_paths))
    if (not os.path.exists(result_png)) and len(npz_paths)==num_npz :
        # 创建 npz_paths 列表
        jpg_paths = []

        # 遍历 jpg_paths 列表，修改后缀名并添加到 npz_paths
        for npz_path in npz_paths:
            # 获取文件名（不含路径）
            file_name = os.path.basename(npz_path)
            # 修改后缀名
            jpg_file_name = os.path.splitext(file_name)[0] + ".jpg"
            # 构建完整路径
            jpg_path = os.path.join(video_folder, jpg_file_name)
            # 添加到 npz_paths 列表
            jpg_paths.append(jpg_path)

        temp_npz = {}
        npz0 = np.load(npz_paths[0])
        temp_npz['x'] = npz0['x']
        temp_npz['y'] = npz0['y']
        temp_npz['all_num'] = npz0['all_num']
        temp_path = os.path.join(video_folder, 'temp.npz')
        # 保存temp_npz到指定路径
        np.savez(temp_path, **temp_npz)
        
        img = cv2.imread(jpg_paths[num_npz-1])
        for j in range(num_npz-1):

            #center0 = find_red_circle_center(cv2.imread(jpg_paths[0]))
            #center1 = find_red_circle_center(cv2.imread(jpg_paths[1]))
            center0 = find_circle_center(cv2.imread(jpg_paths[j]))
            print(f'center0:{center0}')
            center1 = find_circle_center(cv2.imread(jpg_paths[j+1]))
            print(f'center1:{center1}')
            offset = np.array(center0) - np.array(center1)
            print(f'offset : {offset}')
            x,y,all_num = merge_result(temp_path, npz_paths[j+1],offset)
            temp_npz['x'] = x
            temp_npz['y'] = y
            temp_npz['all_num'] = all_num
            np.savez(temp_path, **temp_npz)
            #offset = center0 - center1
            
        os.remove(temp_path)
        for i in range(len(x)):
            cv2.circle(img, (int(x[i]), int(y[i])), 15, (0, 255, 0), 2)  # 绿色空心圆，粗细为 2
            
        # 计算点的个数
        num_points = len(x)
        print(f'融合之后的死亡果蝇数：{num_points}')
        # 在图像左上角显示点的个数
        cv2.putText(img, f"dead:{num_points}", (500, 100), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
        cv2.putText(img, f"all:{all_num}", (500, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
        # 保存图像
        cv2.imwrite(result_png, img)
        # 保存点集数据到 npz 文件
        np.savez(os.path.join(video_folder, 'result.npz'), x=x, y=y,all=all_num,dead=num_points)
    else:
        print(f"文件夹{video_folder}中视频，未完全处理完。结果不融合")

def pro_result_numshow(video_folder,num_npz=3):
    result_png = os.path.join(video_folder, "result.png")
    if os.path.exists(result_png):
        print("视频结果已经完成融合")
        return
    npz_paths = glob.glob(os.path.join(video_folder, "**", "*.npz"), recursive=True)
    if (not os.path.exists(result_png)) and len(npz_paths)==num_npz :
        # 创建 npz_paths 列表
        jpg_paths = []

        # 遍历 jpg_paths 列表，修改后缀名并添加到 npz_paths
        for npz_path in npz_paths:
            # 获取文件名（不含路径）
            file_name = os.path.basename(npz_path)
            # 修改后缀名
            jpg_file_name = os.path.splitext(file_name)[0] + ".jpg"
            # 构建完整路径
            jpg_path = os.path.join(video_folder, jpg_file_name)
            # 添加到 npz_paths 列表
            jpg_paths.append(jpg_path)

        temp_npz = {}
        npz0 = np.load(npz_paths[0])
        temp_npz['x'] = npz0['x']
        temp_npz['y'] = npz0['y']
        temp_npz['all_num'] = npz0['all_num']
        temp_path = os.path.join(video_folder, 'temp.npz')
        # 保存temp_npz到指定路径
        np.savez(temp_path, **temp_npz)
        
        img = cv2.imread(jpg_paths[num_npz-1])
        for j in range(num_npz-1):

            #center0 = find_red_circle_center(cv2.imread(jpg_paths[0]))
            #center1 = find_red_circle_center(cv2.imread(jpg_paths[1]))
            center0 = find_circle_center(cv2.imread(jpg_paths[j]))
            print(f'center0:{center0}')
            center1 = find_circle_center(cv2.imread(jpg_paths[j+1]))
            print(f'center1:{center1}')
            offset = np.array(center0) - np.array(center1)
            print(f'offset : {offset}')
            x,y,all_num = merge_result(temp_path, npz_paths[j+1],offset)
            temp_npz['x'] = x
            temp_npz['y'] = y
            temp_npz['all_num'] = all_num
            np.savez(temp_path, **temp_npz)
            #offset = center0 - center1
            
        os.remove(temp_path)
        for i in range(len(x)):
            cv2.circle(img, (int(x[i]), int(y[i])), 15, (0, 255, 0), 2)  # 绿色空心圆，粗细为 2

        '''
        cv2.circle(img, (int(center0[0]-offset[0]), int(center0[1]-offset[1])), 10, (0, 255, 255), 2)  
        cv2.circle(img, (int(center1[0]), int(center1[1])), 5, (255, 255, 0), 2)  
        
        
         # 加载 npz 文件
        data1 = np.load(npz_paths[0])
        data2 = np.load(npz_paths[1])
        for i in range(len(data1['x'])):
            cv2.circle(img, (int(data1['x'][i]-offset[0]), int(data1['y'][i]-offset[1])), 5, (0, 255, 255), 2)  
        for i in range(len(data2['x'])):
            cv2.circle(img, (int(data2['x'][i]), int(data2['y'][i])), 5, (255, 255, 0), 2)  
        '''
        # 计算点的个数
        num_points = len(x)
        print(f'融合之后的死亡果蝇数：{num_points}')
        # 在图像左上角显示点的个数
        cv2.putText(img, f"dead:{num_points}", (500, 100), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
        cv2.putText(img, f"all:{all_num}", (500, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 2)
        # 保存图像
        cv2.imwrite(result_png, img)
        # 保存点集数据到 npz 文件
        np.savez(os.path.join(video_folder, 'result.npz'), x=x, y=y)
    else:
        print(f"文件夹{video_folder}中视频，未完全处理完。结果不融合")


def add_pro_to_filename(video_path):
    # Split the path into directory, base filename, and extension
    directory, filename = os.path.split(video_path)
    base, ext = os.path.splitext(filename)
    
    # Create new filename with "pro" added
    new_filename = f"{base}pro.mp4"
    
    # Join the directory with the new filename
    new_video_path = os.path.join(directory, new_filename)
    
    return new_video_path
    

# 在主程序中调用此函数
#process_video('Z:/20240811/0/20240811_151637-1.avi', '20240811_151637-1_pro.mp4')
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="处理视频")
    parser.add_argument("video_path", help="视频路径")
    args = parser.parse_args()
    #process_video(args.video_path,add_pro_to_filename(args.video_path))
    process_video(args.video_path)
    #repro_result(args.video_path)
    '''
    npy_path = args.video_path.replace(".mp4", ".npz")
    # 读取npy文件
    data = np.load(npy_path, allow_pickle=True)
    dv,x,y = cout_fly(data['hot_mat'],th=int(0.8*36000))
    print(f'死亡果蝇个数{dv}')
    '''



