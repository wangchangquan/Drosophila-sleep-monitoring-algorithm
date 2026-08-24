# AnlySleep_v3.py
# 与 AnlySleep.py 的主要区别：
# 1. process_seg_folder 函数现在会单独统计 seg 文件夹下 0-23.csv 文件的睡眠信息。
# 2. 0-23.csv 文件对应于原始轨迹文件（位于 seg 文件夹的上级目录），用于计算总目标数（num）。
# 3. 统计结果包含：总目标数(num)、死亡数(dead_num)、睡眠目标数(sleep_num)、
#    睡眠时间均值(ave_sleep)、标准差(std_sleep)、
#    相对存活数的睡眠均值(ave_alive_sleep)及标准差(ave_alive_sleep_std)。
# 4. 最终生成的 sleep_result.xlsx 文件中，每行数据会在原有的汇总统计之后，
#    追加 24 组（对应0-23号文件）详细的统计数据。
# 与 AnlySleep_v3.py 的主要区别：
# 1. 添加统计每个孔的seg数目。
import os
import glob
import pandas as pd
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt

def process_seg_folder(seg_path):
    """
    处理 seg_path 下的所有 CSV 文件
    遍历 CSV 内容：
    1. 若 segment_id 相同，则累加 length (无论是否连续行，只要ID相同都算同一个目标的不同片段?) 
       或者仅仅是处理同一个 CSV 里相同的 ID？
       User request: "对于里面的行，如果segment_id 相同，则将它们的length相加之后存入length_list,否则单独存入length_list。"
       注意：通常 CSV 中的每一行代表一个 segment。如果不同行有相同的 segment_id，说明它们属于同一个目标。
       我们将同一个 CSV 内，相同 segment_id 的所有行的 length 累加。
    2. 不同 CSV 文件的 segment_id 视为不同。
    
    Returns:
        tuple: (length_list, num_seg, seg_alone_result)
        length_list: 包含所有计算出的长度的列表
        num_seg: 有效长度的计数
        seg_alone_result: 包含每个索引(0-23)的统计信息的列表
    """
    length_list = []
    num_seg = 0
    seg_alone_result = []
    
    if not os.path.exists(seg_path):
        return length_list, num_seg, seg_alone_result
        
    # 查找所有 CSV 文件
    csv_files = glob.glob(os.path.join(seg_path, "*.csv"))
    
    for csv_file in csv_files:
        # print(f"  Processing CSV: {os.path.basename(csv_file)}")
        try:
            # 存储当前 CSV 文件中每个 Segment ID 的总长度
            # key: segment_id, value: total_length
            segment_lengths = {}
            
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                
                # 检查必要的列是否存在
                if 'segment_id' not in reader.fieldnames or 'length' not in reader.fieldnames:
                    print(f"    Skipping {os.path.basename(csv_file)}: Missing columns")
                    continue
                
                for row in reader:
                    try:
                        seg_id = row['segment_id']
                        length = float(row['length'])
                        
                        # Filter out lengths greater than 15000
                        if length > 15000:
                            continue
                        
                        num_seg += 1
                        
                        if seg_id in segment_lengths:
                            segment_lengths[seg_id] += length
                        else:
                            segment_lengths[seg_id] = length
                    except ValueError:
                        continue
            
            # 将当前 CSV 统计出的所有长度加入总列表
            length_list.extend(segment_lengths.values())
            
        except Exception as e:
            print(f"    Error reading {os.path.basename(csv_file)}: {e}")
    
    # Divide every value in length_list by 600
    length_list = [x / 600 for x in length_list]
    
    # -------------------------------------------------------------
    # 新增功能: 统计 0-23.csv 的信息
    # -------------------------------------------------------------
    path_path = os.path.dirname(seg_path)
    
    for index in range(24):
        csv_filename = f"{index}.csv"
        path_csv = os.path.join(path_path, csv_filename)
        seg_csv = os.path.join(seg_path, csv_filename)
        
        num = 0
        if os.path.exists(path_csv):
            try:
                with open(path_csv, 'r') as f:
                    reader = csv.reader(f)
                    first_row = next(reader, None)
                    if first_row:
                         num = len(first_row) // 2
            except Exception as e:
                print(f"    Error reading {path_csv}: {e}")
                
        dead_num = 0
        sleep_num = 0
        ave_sleep = 0
        std_sleep = 0
        alone_seg_num = 0
        ave_alive_sleep = 0
        ave_alive_sleep_std = 0
        
        if os.path.exists(seg_csv):
            try:
                current_segment_lengths = {}
                with open(seg_csv, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    
                    if 'segment_id' in reader.fieldnames and 'length' in reader.fieldnames:
                        for row in reader:
                            try:
                                seg_id = row['segment_id']
                                length = float(row['length'])
                                
                                if length > 15000:
                                    dead_num += 1
                                    continue
                                #累加每个孔的seg个数
                                alone_seg_num+=1
                                if seg_id in current_segment_lengths:
                                    current_segment_lengths[seg_id] += length
                                else:
                                    current_segment_lengths[seg_id] = length
                            except ValueError:
                                continue
                
                alive_num = num - dead_num
                
                # sleep_num: 有效length之后，出现的不重复seg_id个数
                sleep_num = len(current_segment_lengths)
                
                # 统计和计算
                valid_lengths_sec = [l / 600 for l in current_segment_lengths.values()]
                
                if valid_lengths_sec:
                    ave_sleep = np.mean(valid_lengths_sec)
                    std_sleep = np.std(valid_lengths_sec, ddof=0)
                    
                    if alive_num > 0:
                        all_length = sum(valid_lengths_sec)
                        ave_alive_sleep = all_length / alive_num
                        
                        # 计算 segment_lengths[seg_id] 相对 alive_num 个数的标准差
                        # 补足 0
                        zeros_needed = max(0, int(alive_num - len(valid_lengths_sec)))
                        full_pop = valid_lengths_sec + [0] * zeros_needed
                        ave_alive_sleep_std = np.std(full_pop, ddof=0)
                        
            except Exception as e:
                 print(f"    Error processing seg csv {seg_csv}: {e}")
        
        seg_alone_result.append({
            'num': num,
            'dead_num': dead_num,
            'sleep_num': sleep_num,
            'seg_num': alone_seg_num,
            'ave_sleep': ave_sleep,
            'std_sleep': std_sleep,
            'ave_alive_sleep': ave_alive_sleep,
            'ave_alive_sleep_std': ave_alive_sleep_std
        })
            
    return length_list, num_seg, seg_alone_result

def process_folder(folder_path):
    """
    处理指定文件夹下的avi和xlsx文件
    1. 查找所有avi文件，按数字文件名排序
    2. 过滤掉小于10MB的文件
    3. 读取对应的xlsx文件中的 'all number' 列并打印
    """
    if not os.path.isdir(folder_path):
        print(f"Error: Directory not found: {folder_path}")
        return

    # 1. 查找所有avi文件
    # 使用 glob 查找 .avi 文件
    avi_pattern = os.path.join(folder_path, "*.avi")
    avi_files = glob.glob(avi_pattern)
    
    valid_avi_list = []
    
    for avi_path in avi_files:
        filename = os.path.basename(avi_path)
        name_no_ext = os.path.splitext(filename)[0]
        
        # 检查文件名是否为纯数字
        if not name_no_ext.isdigit():
            # print(f"Skipping non-numeric filename: {filename}")
            continue
            
        # 2. 检查文件大小 (10MB = 10 * 1024 * 1024 bytes)
        try:
            file_size = os.path.getsize(avi_path)
            if file_size < 40 * 1024 * 1024:
                print(f"Skipping {filename}: size {file_size/1024/1024:.2f}MB < 40MB")
                continue
                
            valid_avi_list.append((int(name_no_ext), avi_path))
        except OSError as e:
            print(f"Error accessing file {filename}: {e}")
            continue
    
    # 按从大到小排序 (用户最初说是从小到大，这里按题目要求 '按从小到大排序' 实现)
    # 修正: 用户说 "按从小到大排序存入一个list"
    valid_avi_list.sort(key=lambda x: x[0])
    
    print(f"Found {len(valid_avi_list)} valid avi files to process.")
    print("-" * 50)
    
    results = []
    all_length_data = {} # 用于存储每个avi对应的长度列表
    all_num_seg_data = {} # 用于存储每个avi对应的num_seg
    all_seg_alone_data = {}
    
    # 3. 处理每个文件
    for _, avi_path in valid_avi_list:
        base_name = os.path.splitext(os.path.basename(avi_path))[0]
        xlsx_path = os.path.join(folder_path, f"{base_name}.xlsx")
        avi_filename = os.path.basename(avi_path)
        
        print(f"Processing: {avi_filename}", end=" -> ")
        
        all_num_val = None
        dead_num_val = None
        
        if os.path.exists(xlsx_path):
            try:
                # 读取Excel文件
                df = pd.read_excel(xlsx_path)
                
                # 清理列名，去除可能存在的空格
                df.columns = [str(col).strip() for col in df.columns]
                
                # 读取 all number
                if 'all number' in df.columns:
                    values = df['all number'].values
                    if len(values) > 0:
                        all_num_val = values[0]
                        print(f"all number: {all_num_val}", end=", ")
                else:
                    print(f"'all number' not found", end=", ")
                
                # 读取 dead number
                if 'dead number' in df.columns:
                    values = df['dead number'].values
                    if len(values) > 0:
                        dead_num_val = values[0]
                        print(f"dead number: {dead_num_val}")
                else:
                    print(f"'dead number' not found")

            except Exception as e:
                print(f"Error reading xlsx: {e}")
        else:
            print(f"XLSX file not found: {os.path.basename(xlsx_path)}")
            
        if all_num_val is not None:
            results.append({
                'filename': avi_filename,
                'all_number': all_num_val,
                'dead_number': dead_num_val
            })
            
        # 查找 seg 路径并打印其中的文件名
        # 规则: 相同目录下的 sleep 文件夹 -> 以 avi文件名(不含扩展名) 开头并以 _Path 结尾的文件夹 -> seg 文件夹
        sleep_dir = os.path.join(folder_path, 'sleep')
        path_dir_name = f"{base_name}_Path"
        path_dir = os.path.join(sleep_dir, path_dir_name)
        seg_path = os.path.join(path_dir, 'seg')
        
        if os.path.isdir(seg_path):
            print(f"Processing Seg Path: {seg_path}")
            # 调用新函数处理seg目录
            length_list, num_seg, seg_alone_result = process_seg_folder(seg_path)
            all_length_data[avi_filename] = length_list
            all_num_seg_data[avi_filename] = num_seg
            all_seg_alone_data[avi_filename] = seg_alone_result
            print(f"  Extracted lengths: {len(length_list)} items, {num_seg} valid segments")
            # print(f"  Lengths: {length_list}")
        else:
            # print(f"Seg path not found for {avi_filename}: {seg_path}")
            pass

    print("-" * 50)
    print("Results List:")
    print(results)
    print("\nLength Data Extraction Summary:")
    for filename, lengths in all_length_data.items():
        print(f"{filename}: {len(lengths)} flies found")
    
    # --- Calculation & Plotting ---
    final_stats = []
    excel_data = []
    
    for item in results:
        fname = item['filename']
        all_num = item['all_number']
        dead_num = item['dead_number']
        
        # 1. num_alive
        if all_num is None or dead_num is None:
            print(f"Skipping stats for {fname}: Missing all_number or dead_number")
            continue
            
        num_alive = all_num - dead_num
        if num_alive <= 0:
            print(f"Skipping stats for {fname}: num_alive <= 0 ({num_alive})")
            continue
            
        # Get length_list and num_seg
        lengths = all_length_data.get(fname, [])
        num_seg = all_num_seg_data.get(fname, 0)
        seg_alone_result = all_seg_alone_data.get(fname, [])
        
        # 2. ave_sleeptime
        total_sleep = sum(lengths)
        ave_sleeptime = total_sleep / num_alive
        
        # 3. std calculation
        # Construct the full population of sleep times
        # Active flies have times in 'lengths'. Others (num_alive - len(lengths)) have 0.
        # Note: If len(lengths) > num_alive, we trunc or keep all? 
        # Assuming len(lengths) <= num_alive usually. If not, just use lengths as is?
        # User said: "length_list为活跃数，其余的是0" implies we fill up to num_alive.
        
        full_population = list(lengths)
        zeros_to_add = int(num_alive - len(lengths))
        if zeros_to_add > 0:
            full_population.extend([0] * zeros_to_add)
        
        # Calculate STD
        # using numpy std. ddof=0 or 1? defaulting to ddof=0 (population) unless sample specified?
        # Usually for error bars on biological data, sample std dev (ddof=1) is preferred.
        std_val = np.std(full_population, ddof=0) 
        
        # New calculations for "all sleep"
        sleep_num = len(lengths)
        if sleep_num > 0:
            ave_sleep_only = np.mean(lengths)
            std_sleep_only = np.std(lengths, ddof=0)
        else:
            ave_sleep_only = 0
            std_sleep_only = 0

        video_name_no_ext = os.path.splitext(fname)[0]

        row_data = {
            'video name': video_name_no_ext,
            'all num': all_num,
            'alive num': num_alive,
            'segments num': num_seg,
            'sleep num': sleep_num,
            'ave_sleeptime(all alive)': ave_sleeptime,
            'std_val(all alive)': std_val,
            'ave_sleeptime(all sleep)': ave_sleep_only,
            'std_val(all sleep)': std_sleep_only
        }
        
        # Add seg_alone_result data
        for i, res in enumerate(seg_alone_result):
            prefix = str(i)
            row_data[f'{prefix}_num'] = res['num']
            row_data[f'{prefix}_dead_num'] = res['dead_num']
            row_data[f'{prefix}_sleep_num'] = res['sleep_num']
            row_data[f'{prefix}_seg_num'] = res['seg_num']
            row_data[f'{prefix}_ave_sleep'] = res['ave_sleep']
            row_data[f'{prefix}_std_sleep'] = res['std_sleep']
            row_data[f'{prefix}_ave_alive_sleep'] = res['ave_alive_sleep']
            row_data[f'{prefix}_ave_alive_sleep_std'] = res['ave_alive_sleep_std']

        excel_data.append(row_data)

        # 4. Store in dict
        item['num_alive'] = num_alive
        item['ave_sleeptime'] = ave_sleeptime
        item['std'] = std_val
        item['num_segments'] = num_seg
        
        final_stats.append({
            'filename': fname,
            'ave': ave_sleeptime,
            'std': std_val
        })
        
        print(f"Stats for {fname}: Alive={num_alive}, Ave={ave_sleeptime:.4f}, Std={std_val:.4f}")

    # Save Excel
    if excel_data:
        sleep_dir = os.path.join(folder_path, 'sleep')
        if not os.path.exists(sleep_dir):
            os.makedirs(sleep_dir)
        
        df_result = pd.DataFrame(excel_data)
        excel_path = os.path.join(sleep_dir, 'sleep_result.xlsx')
        df_result.to_excel(excel_path, index=False)
        print(f"Results saved to: {excel_path}")

    # 5. Plotting
    if final_stats:
        # Sort by filename if possible (assuming numeric prefixes)
        # They were already processed in order in valid_avi_list
        # But final_stats order follows results order which followed valid_avi_list
        
        filenames = [x['filename'] for x in final_stats]
        aves = [x['ave'] for x in final_stats]
        stds = [x['std'] for x in final_stats]
        
        plt.figure(figsize=(12, 6))
        
        # User asked for: "横坐标为avi_filename，纵坐标为分钟" and "绘出所有的ave_sleeptime与std"
        # Using error bars for STD
        x_pos = np.arange(len(filenames))
        
        plt.bar(x_pos, aves, yerr=stds, align='center', alpha=0.7, ecolor='black', capsize=10)
        plt.xticks(x_pos, filenames, rotation=45, ha='right')
        plt.ylabel('Time (minutes)')
        plt.xlabel('AVI Filename')
        plt.title('Average Sleep Time per Alive Fly with STD')
        plt.tight_layout()
        
        sleep_dir = os.path.join(folder_path, 'sleep')
        if not os.path.exists(sleep_dir):
            os.makedirs(sleep_dir)
        plot_path = os.path.join(sleep_dir, 'sleep_stats_plot.png')
        plt.savefig(plot_path)
        print(f"Plot saved to: {plot_path}")
        # plt.show() # Uncomment if running in an environment with display
        
    return results, all_length_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze sleep data from video folders.")
    parser.add_argument("dir", help="Directory containing avi and xlsx files")
    
    args = parser.parse_args()
    
    process_folder(args.dir)
