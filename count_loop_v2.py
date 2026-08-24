#v2:处理果蝇运动距离的程序
import os
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys
import queue
#from fly_count_v4 import pro_result_num
import pandas as pd
import numpy as np

gpu_queue = queue.Queue()

def get_gpu_count():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.device_count()
    except ImportError:
        pass
    
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True)
        count = len([x for x in result.stdout.strip().split('\n') if x])
        return count if count > 0 else 1
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 1

'''
def is_being_written(file_path):
    try:
        with open(file_path, 'rb') as f:
            f.seek(0, os.SEEK_END)
        return False
    except IOError:
        print(f'文件{file_path}正在被写入')
        return True
'''

def is_being_written(file_path):
    try:
        initial_size = os.path.getsize(file_path)
        #time.sleep(10)
        new_size = os.path.getsize(file_path)

        if new_size != initial_size:
            print(f'文件{file_path}正在被写入')
            return True
        else:
            return False

    except IOError as e:
        print(f'无法访问文件{file_path}: {e}')
        return False

def process(file_path):
    # 从队列中取出一个空闲的 GPU ID
    gpu_id = gpu_queue.get()
    try:
        env = os.environ.copy()
        # 通过环境变量指定目标GPU，这样YOLO只会看到这一个指定的GPU，并将其视为默认设备 (cuda:0)
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        # Call the external Python script with the file path as an argument
        subprocess.run(['python', 'fly_count_v9-2.py', file_path], env=env)
    finally:
        # 子进程运行结束后，归还该 GPU ID 以供下一个视频使用
        gpu_queue.put(gpu_id)

def find_avi_files(directory,proed_list = set()):
    avi_files = []
    write_list = []
    for dirpath, _, filenames in os.walk(directory):
        for filename in filenames:
            if filename.endswith(('.avi', '.mp4')):
            #if filename.endswith(('.avi')):
                file_path = os.path.join(dirpath, filename)
                npz_file_path =  file_path.rsplit('.', 1)[0] + '.npz'
                if os.path.exists(npz_file_path):
                    #print("同名的 .npz 文件存在")
                    continue
                if file_path in proed_list:
                    continue
                if not is_being_written(file_path):
                    # Check if file size is greater than 10MB (10 * 1024 * 1024 bytes)
                    try:
                        file_size = os.path.getsize(file_path)
                        if file_size > 10 * 1024 * 1024:  # 10MB in bytes
                            avi_files.append(file_path)
                        else:
                            print(f'文件{file_path}小于10MB，跳过处理')
                    except OSError as e:
                        print(f'无法获取文件大小{file_path}: {e}')
                else:
                    write_list.append(file_path)
    return avi_files, write_list

def check_result_png_in_subdirs(dir_path):
    all_exist = True
    for subdir in os.listdir(dir_path):
        subdir_path = os.path.join(dir_path, subdir)
        if os.path.isdir(subdir_path):
            if not os.path.exists(os.path.join(subdir_path, 'result.png')):
                print(f"'result.png' 不存在于: {subdir_path}，尝试融合结果")
                pro_result_num(subdir_path)
                all_exist = False
            else:
                print(f"'result.png' 存在于: {subdir_path}")
    return all_exist

def generate_npz_stats(dir):
    result_xlsx_path = os.path.join(dir, 'result.xlsx')
    if os.path.exists(result_xlsx_path):
        # Read the result.xlsx and print contents
        df = pd.read_excel(result_xlsx_path)
        # 禁用打印行号(默认索引)
        #pd.set_option('display.show_row_idx', False)
        #print(df)
        print(df.to_string(index=False))
    else:
        # Initialize empty list to hold data
        data_list = []
        # List to collect tuples of (folder_num, npz_path)
        npz_files = []
        # Traverse dir and subdirectories
        for root, dirs, files in os.walk(dir):
            for file in files:
                if file == 'result.npz':
                    npz_path = os.path.join(root, file)
                    parent_dir = os.path.basename(os.path.dirname(npz_path))
                    try:
                        folder_num = int(parent_dir)
                    except ValueError:
                        # If folder name is not a number, skip this file
                        continue
                    npz_files.append((folder_num, npz_path))

        # Sort the npz_files according to folder_num
        npz_files.sort(key=lambda x: x[0])

        # For each npz file, load data and collect info
        for folder_num, npz_path in npz_files:
            data = np.load(npz_path)
            all_num = data['all']
            dead_num = data['dead']
            path_name = os.path.dirname(npz_path)
            data_list.append([path_name, all_num, dead_num])

        # Create a DataFrame with column headers
        df = pd.DataFrame(data_list, columns=['path', 'all', 'dead'])

        # Save to result.xlsx in dir
        result_xlsx_path = os.path.join(dir, 'result.xlsx')
        df.to_excel(result_xlsx_path, index=False)



def main():
    if len(sys.argv) != 2:
        print("Usage: python script.py <directory_path>")
        sys.exit(1)
    
    pro_dir = sys.argv[1]
    
    max_workers = 12
    gpu_count = get_gpu_count()
    print(f"-> 检测到 {gpu_count} 个GPU，将分配 {max_workers} 个线程处理任务并均分到各个GPU上 <-")

    # 根据 max_workers 的数量预填 GPU ID 队列，实现多线程轮询分配
    # 假设有 6 个线程 (max_workers), 2 个 GPU，就会向队列放入: 0, 1, 0, 1, 0, 1
    for i in range(max_workers):
        gpu_queue.put(i % gpu_count)
        
    # Check if the provided directory exists
    if not os.path.exists(pro_dir):
        print(f"Error: '{pro_dir}' 目录不存在")
        sys.exit(1)
    else:
        print(f"目录 '{pro_dir}' 存在，开始进入处理流程...")
        
    proed_list = set()
    sleep_main_run = False

    while True:
        avi_list, write_list = find_avi_files(pro_dir,proed_list)
        print(avi_list)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            for avi_file in avi_list:
                if avi_file not in proed_list:
                    future = executor.submit(process, avi_file)
                    futures.append(future)
                    proed_list.add(avi_file)
            
            for future in futures:
                future.result()  # Wait for all tasks to complete
        
        # if check_result_png_in_subdirs(pro_dir):
        #     generate_npz_stats(pro_dir)
        #     print("所有视频都已经处理完成")
        # else:
        #     print("视频还未处理完")
        time.sleep(10)
        if not avi_list and not write_list:
            if not sleep_main_run:
                subprocess.run(['python', 'SleepMain_v1.py', pro_dir])
                sleep_main_run = True


if __name__ == "__main__":
    main()
