import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import csv
import math
import random  # Add this for random sampling
import sys
import pandas as pd
#from FlyVelocityVisualization_v3 import read_csv_to_vectors
from FlyVelocityVisualization_v3 import read_csv_to_vectors
def calc_min_distances_sum(coords1, coords2):
    """c_min_distances_sum(coords1, coords2):
    计算两行坐标点之间的最小距离和，使用索引直接访问坐标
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

        if 3 < min_dist and min_dist< 40:
            min_distances_sum += min_dist
        
    return min_distances_sum

def calc_total_distances(vectors):
    """
    计算所有相邻行之间的最小距离和的总和，并返回每次的距离列表
    
    参数:
    vectors: 包含所有行数据的列表
    
    返回:
    tuple: (float, list) 总和和每次的距离列表
    """
    total_sum = 0
    distances_list = []  # List to store each distance
    
    # 从第二行开始，计算每一行与前一行之间的最小距离和
    for i in range(1, len(vectors)):
        dist = calc_min_distances_sum(vectors[i-1], vectors[i])
        total_sum += dist
        distances_list.append(dist)  # Store each distance in the list
    
    return total_sum, distances_list

def sort_centers_top_left_to_bottom_right(centers, rows=4, cols=6):
    """
    Sort cell centers from top-left to bottom-right in a grid layout.
    
    Args:
        centers: List of (x, y) coordinates of cell centers
        rows: Number of rows in the grid
        cols: Number of columns in the grid
        
    Returns:
        List of sorted cell centers
    """
    if len(centers) != rows * cols:
        print(f"Warning: Expected {rows * cols} centers but got {len(centers)}. Sorting may be inaccurate.")
    
    # Create a list of (x, y, index) tuples
    indexed_centers = [(x, y, i) for i, (x, y) in enumerate(centers)]
    
    # First sort by y-coordinate (vertically)
    sorted_by_y = sorted(indexed_centers, key=lambda c: c[1])
    
    # Group centers by rows (assuming rows * cols centers total)
    rows_of_centers = [sorted_by_y[i:i+cols] for i in range(0, len(sorted_by_y), cols)]
    
    # Sort each row by x-coordinate (horizontally)
    for i in range(len(rows_of_centers)):
        rows_of_centers[i] = sorted(rows_of_centers[i], key=lambda c: c[0])
    
    # Flatten the list and extract the original centers in new order using original indices
    sorted_indices = [c[2] for row in rows_of_centers for c in row]
    sorted_centers = [centers[i] for i in sorted_indices]
    
    return sorted_centers

def detect_yellow_region(image_input, show_results=False):
    """
    Detect yellow regions in an image and draw a 4x6 grid over them.
    
    Args:
        image_input: Either an image path (string) or an image matrix (numpy array)
        show_results: Whether to display the results using matplotlib
        
    Returns:
        tuple: (result_image, rotated_rect_image, grid_image, cell_centers_list)
    """
    # Check if input is a path or an image matrix
    if isinstance(image_input, str):
        # Input is a path
        if not os.path.exists(image_input):
            print(f"Error: File not found at {image_input}")
            return None
            
        try:
            # Use numpy to read the file and then convert to OpenCV format
            img = cv2.imdecode(np.fromfile(image_input, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"Error: Failed to decode image at {image_input}")
                return None
        except Exception as e:
            print(f"Error reading image: {e}")
            return None
    else:
        # Input is already an image matrix
        img = image_input.copy()
    
    # Convert to grayscale for processing (adopted from bw_test_v2.py)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. 使用70做阈值分割 (from bw_test_v2.py)
    _, binary = cv2.threshold(gray, 70, 255, cv2.THRESH_BINARY)
    print("步骤1: 完成阈值分割 (阈值=70)")
    
    # 2. 找出最大的连通域
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        print("错误: 未找到连通域")
        return None
    
    # 找到面积最大的连通域
    largest_contour = max(contours, key=cv2.contourArea)
    
    # 对最大连通域进行开运算 (from bw_test_v2.py)
    # 创建一个只包含最大连通域的掩码
    contour_mask = np.zeros_like(binary)
    cv2.drawContours(contour_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
    
    # 定义15x15方形核
    kernel_size = 15
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    
    # 执行开运算
    yellow_mask = cv2.morphologyEx(contour_mask, cv2.MORPH_OPEN, kernel)
    print(f"步骤2.1: 对最大连通域进行开运算 (核大小={kernel_size}x{kernel_size})")
    
    # 在开运算后的掩码上重新找轮廓
    opened_contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not opened_contours:
        print("错误: 开运算后未找到连通域")
        return None
        
    # 找到开运算后最大的连通域
    final_contour = max(opened_contours, key=cv2.contourArea)
    largest_area = cv2.contourArea(final_contour)
    print(f"步骤2.2: 找到处理后的最大连通域，面积={largest_area:.1f}")
    
    # 将处理后的轮廓作为主要轮廓使用
    contours = [final_contour]
    
    # Create a copy of the original image for drawing
    result = img.copy()
    rotated_rect_img = img.copy()
    grid_img = img.copy()  # New image for grid visualization
    
    # List to store valid contours and cell centers
    valid_contours = []
    cell_centers_list = []  # List to store all cell centers
    radius=0
    rect = None # Initialize rect
    binary = np.zeros_like(gray) # Initialize binary for visualization

    # If contours are found
    if contours and len(contours) > 0:
        # --- NEW LOGIC START: Adopted from bw_test_v2.py ---
        # Use the final_contour from preprocessing steps above
        print(f"Largest region area: {cv2.contourArea(final_contour):.1f}")

        # 用旋转矩形拟合处理后的最大连通域 (from bw_test_v2.py)
        rect = cv2.minAreaRect(final_contour)
        center, (width, height), angle = rect
        print(f"旋转矩形 - 中心:({center[0]:.1f}, {center[1]:.1f}), 尺寸:{width:.1f}x{height:.1f}, 角度:{angle:.1f}°")
        
        # 缩进处理：旋转矩形每条边向内缩进90像素，最左边再额外缩进70像素 (from bw_test_v2.py)
        shrink_amount = 90
        left_extra_shrink = 70
        
        # 先创建基本缩进的矩形
        basic_width = max(width - 2 * shrink_amount, 1)
        basic_height = max(height - 2 * shrink_amount, 1)
        basic_rect = (center, (basic_width, basic_height), angle)
        
        # 获取基本矩形的四个顶点
        shrunk_points = cv2.boxPoints(basic_rect)
        
        # 找到x坐标最小的两个顶点，它们构成了屏幕上的"左边"
        sorted_indices = np.argsort(shrunk_points[:, 0])
        left_indices = sorted_indices[:2]
        
        # 将这两个顶点的x坐标向右移动70像素
        shrunk_points[left_indices, 0] += left_extra_shrink
        
        print(f"缩进矩形 - 中心:({center[0]:.1f}, {center[1]:.1f}), 基本尺寸:{basic_width:.1f}x{basic_height:.1f}")
        print(f"        左边额外向内缩进: {left_extra_shrink}像素")
        
        # 使用缩进后的顶点绘制矩形
        box = np.int32(shrunk_points)
        
        # Draw the rotated rectangle on the respective images
        cv2.drawContours(rotated_rect_img, [box], 0, (0, 0, 255), 2)
        cv2.drawContours(grid_img, [box], 0, (0, 0, 255), 2)
        
        # The grid drawing logic using the shrunk red rectangle
        if rect is not None:
            # Calculate the bounding box of the shrunk red rectangle
            shrunk_rect_bounds = cv2.boundingRect(box)
            rect_x, rect_y, rect_w, rect_h = shrunk_rect_bounds
            
            # Calculate the center of the shrunk rectangle
            shrunk_center_x = rect_x + rect_w / 2
            shrunk_center_y = rect_y + rect_h / 2
            
            # Use the actual shrunk rectangle dimensions
            width = rect_w
            height = rect_h
            
            # Get the angle from the shrunk rectangle bounds
            shrunk_rect = cv2.minAreaRect(box)
            (_, _), (_, _), angle = shrunk_rect
            
            # Make sure width is the longer side
            if width < height:
                width, height = height, width
                angle += 90
            print(f'angle : {angle:.1f}°')
            # Create rotation matrix using the shrunk center
            if angle > 45:
                M = cv2.getRotationMatrix2D((shrunk_center_x, shrunk_center_y), -(90-angle), 1.0)
            else:
                M = cv2.getRotationMatrix2D((shrunk_center_x, shrunk_center_y), -angle, 1.0)
            # Calculate grid cell dimensions based on the red rectangle
            cell_width = width / 6
            cell_height = height / 4
            radius = (cell_width + cell_height) / 4
            
            for row in range(4):
                for col in range(6):
                    # Calculate the center of each cell relative to the shrunk rectangle
                    cell_center_x = shrunk_center_x - width/2 + (col + 0.5) * cell_width
                    cell_center_y = shrunk_center_y - height/2 + (row + 0.5) * cell_height
                    print(f"细胞中心坐标 (行{row} 列{col}): ({cell_center_x:.1f}, {cell_center_y:.1f})")
                    
                    # Apply rotation to get the rotated cell center
                    cell_center = np.array([cell_center_x, cell_center_y, 1]).reshape(3, 1)
                    rotated_cell_center = np.matmul(M, cell_center)
                    
                    cell_center_rotated = (int(rotated_cell_center[0]), int(rotated_cell_center[1]))
                    print(f"旋转后细胞中心坐标 (行{row} 列{col}): {cell_center_rotated}")
                    
                    # Add to the list of cell centers
                    cell_centers_list.append(cell_center_rotated)
                    
                    # Draw the center point
                    cv2.circle(grid_img, cell_center_rotated, 3, (0, 0, 255), -1)
                    
                    # Draw rotated rectangle for each cell
                    # First, create rectangle points at unrotated position
                    rect_half_width = cell_width / 2
                    rect_half_height = cell_height / 2
                    
                    # Define the 4 corners of the cell rectangle (before rotation)
                    tl = np.array([cell_center_x - rect_half_width, cell_center_y - rect_half_height, 1]).reshape(3, 1)
                    tr = np.array([cell_center_x + rect_half_width, cell_center_y - rect_half_height, 1]).reshape(3, 1)
                    br = np.array([cell_center_x + rect_half_width, cell_center_y + rect_half_height, 1]).reshape(3, 1)
                    bl = np.array([cell_center_x - rect_half_width, cell_center_y + rect_half_height, 1]).reshape(3, 1)
                    
                    # Apply rotation to each corner
                    rotated_tl = np.matmul(M, tl)
                    rotated_tr = np.matmul(M, tr)
                    rotated_br = np.matmul(M, br)
                    rotated_bl = np.matmul(M, bl)
                    
                    # Convert to integer coordinates
                    tl_point = (int(rotated_tl[0]), int(rotated_tl[1]))
                    tr_point = (int(rotated_tr[0]), int(rotated_tr[1]))
                    br_point = (int(rotated_br[0]), int(rotated_br[1]))
                    bl_point = (int(rotated_bl[0]), int(rotated_bl[1]))
                    
                    # Create contour points from the corners
                    rect_contour = np.array([tl_point, tr_point, br_point, bl_point], dtype=np.int32)
                    
                    # Draw the rotated rectangle for each cell
                    cv2.drawContours(grid_img, [rect_contour], 0, (0, 255, 255), 1)
    
            # Sort the cell centers from top-left to bottom-right
            sorted_cell_centers = sort_centers_top_left_to_bottom_right(cell_centers_list)
            
            # Clear the original list and replace with sorted centers
            cell_centers_list.clear()
            cell_centers_list.extend(sorted_cell_centers)
            
            # Draw the index numbers next to each cell center
            for idx, (x, y) in enumerate(cell_centers_list):
                # Position text slightly offset from the center
                text_position = (x + 10, y - 10)
                
                # Draw the index number with a distinctive appearance
                cv2.putText(grid_img, str(idx), text_position, 
                            cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 0, 0), 2)
    
        # --- NEW LOGIC END ---
        
        # --- ORIGINAL LOGIC for circle fitting (kept as requested) ---
        # This part still uses the original 'contours' list found before opening.
        # Filter out contours with area less than 50000 for the circle drawing part
        filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= 50000]
        print(f"Regions for circle fitting (area >= 50000): {len(filtered_contours)}")

        # Process each valid contour individually
        for contour in filtered_contours:
            # Get the minimum enclosing circle
            (x, y), radius = cv2.minEnclosingCircle(contour)
            center = (int(x), int(y))
            radius = int(radius)
            
            # Only draw if the radius is >= 150 pixels
            if radius >= 150:
                valid_contours.append(contour)
                cv2.circle(result, center, radius, (0, 255, 0), 2)
                cv2.circle(result, center, 5, (0, 0, 255), -1)
    
        print(f"Valid yellow regions (radius ≥ 150 pixels): {len(valid_contours)}")
    
    if not valid_contours:
        print("No yellow regions matching size criteria detected")
    
    # Display results if requested
    if show_results:
        plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 3, 1)
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title('Original Image')
        
        plt.subplot(2, 3, 2)
        plt.imshow(binary, cmap='gray')
        plt.title('Binary Threshold (70)')
        
        plt.subplot(2, 3, 3)
        plt.imshow(yellow_mask, cmap='gray')
        plt.title('After Morphological Opening')
        
        plt.subplot(2, 3, 4)
        plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        plt.title('Detected Regions with Circles')
        
        plt.subplot(2, 3, 5)
        plt.imshow(cv2.cvtColor(rotated_rect_img, cv2.COLOR_BGR2RGB))
        plt.title('Shrunk Rotated Rectangle')
        
        plt.subplot(2, 3, 6)
        plt.imshow(cv2.cvtColor(grid_img, cv2.COLOR_BGR2RGB))
        plt.title('4x6 Grid with Cell Centers and Rectangles')
        
        plt.tight_layout()
        plt.show()
     
    return result, rotated_rect_img, grid_img, cell_centers_list,radius

def assignPoint(csv_path, cell_centers_list):
    """
    Assign points from CSV to the closest cell center and save them into categorized CSV files.
    
    Args:
        csv_path: Path to the CSV file containing coordinates
        cell_centers_list: List of cell centers
    
    Returns:
        dict: Dictionary of categorized points
    """
    # Read the CSV file and convert to vectors
    vectors = read_csv_to_vectors(csv_path)
    
    # Create a three-dimensional matrix to store points by category and row
    # Ensure cell_centers_list is not empty before creating categorized_points
    if not cell_centers_list:
        print("Error: cell_centers_list is empty. Cannot assign points.")
        return {} 
    categorized_points = {i: [[] for _ in range(len(vectors))] for i in range(len(cell_centers_list))}
    
    # Assign each point to the nearest cell center
    for row_idx, row in enumerate(vectors):
        # Iterate through the row in steps of 2 to get (x, y) pairs
        for i in range(0, len(row), 2):
            x, y = row[i], row[i + 1]
            min_distance = float('inf')
            closest_center_idx = -1
            
            for idx, (cx, cy) in enumerate(cell_centers_list):
                distance = math.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                if distance < min_distance:
                    min_distance = distance
                    closest_center_idx = idx
            
            # Add the point to the corresponding category and row
            # Check if closest_center_idx is valid before accessing categorized_points
            if closest_center_idx != -1 and closest_center_idx < len(cell_centers_list) and min_distance < 250:
                categorized_points[closest_center_idx][row_idx].append((x, y))
            else:
                print(f"Warning: Point ({x}, {y}) could not be assigned to a valid center.")

    # Create the output directory based on csv_path name, located in the same parent directory
    base_name = os.path.splitext(os.path.basename(csv_path))[0]
    parent_dir = os.path.dirname(csv_path)
    output_dir_name = f"{base_name}_pro_video"
    output_dir = os.path.join(parent_dir, output_dir_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # Save categorized points into separate CSV files inside the new directory
    for category, rows in categorized_points.items():
        output_file = os.path.join(output_dir, f"{category}.csv")
        with open(output_file, mode='w', newline='') as file:
            writer = csv.writer(file)
            for row in rows:
                if row:  # Only write rows with data
                    # Ensure data is written correctly, even if only one point
                    flat_row = [f"{p[0]},{p[1]}" for p in row]
                    writer.writerow(flat_row)
    
    print(f"Categorized points saved in '{output_dir}'.")
    return categorized_points

def count_points_in_vectors(vectors):
    """
    Count the number of points in each row of vectors.
    
    Args:
        vectors: List of vectors, each vector is a list of coordinates
    
    Returns:
        list: Number of points in each vector (row)
    """
    # Each vector contains coordinates as [x1, y1, x2, y2, ...], so divide by 2
    return [len(vector) // 2 for vector in vectors]

def get_mode_from_sample(point_counts, sample_size=100):
    """
    Get the mode (most common value) from a sample of the point counts.
    
    Args:
        point_counts: List of point counts for each row
        sample_size: Number of samples to take for finding the mode
    
    Returns:
        int: The mode of the sampled point counts
    """
    # If we have fewer points than the sample size, use all points
    if len(point_counts) <= sample_size:
        sample = point_counts
    else:
        # Sample randomly
        sample = random.sample(point_counts, sample_size)
    
    # Count occurrences of each value
    count_dict = {}
    for value in sample:
        if value in count_dict:
            count_dict[value] += 1
        else:
            count_dict[value] = 1
    
    # Find the value with the highest count
    mode = max(count_dict, key=count_dict.get)
    return mode

def process_categorized_points(categorized_points, csv_path, cell_centers):
    """
    Process categorized points to calculate distances, save lists as a matrix, and save totals as a column vector.
    Also analyze points from .npz files relative to cell centers.
    
    Args:
        categorized_points: Dictionary of categorized points by cell center
        csv_path: Path to the original CSV file (used for naming outputs and finding NPZ)
        cell_centers: List of cell center coordinates
    
    Returns:
        float: The average of all non-zero values in all_totals
    """
    # Initialize lists to store totals and distance lists
    all_totals = []
    all_distance_lists = []
    
    # Derive paths and names
    parent_dir = os.path.dirname(csv_path) # This is the output directory for results
    base_name = os.path.splitext(os.path.basename(csv_path))[0]
    npz_path = os.path.join(parent_dir, f"{base_name}.npz") # Specific NPZ file name based on csv_path
    matrix_file = os.path.join(parent_dir, f"{base_name}_path.csv") # Output file in parent_dir
    totals_file = os.path.join(parent_dir, f"{base_name}_all.csv") # Output file in parent_dir
    
    # Initialize dead_list with the same length as cell_centers, set to 0
    dead_list = [0] * len(cell_centers)
    
    # Process the specific NPZ file if it exists
    if os.path.exists(npz_path):
        print(f"Found NPZ file: {npz_path}")
        # Load x and y vectors from the npz file
        try:
            npz_data = np.load(npz_path)
            if 'x' in npz_data and 'y' in npz_data:
                x = npz_data['x']
                y = npz_data['y']
                
                # Classify each point to the nearest cell center
                for i in range(len(x)):
                    min_distance = float('inf')
                    closest_center_idx = -1
                    
                    # Ensure cell_centers is not empty
                    if cell_centers:
                        for idx, (cx, cy) in enumerate(cell_centers):
                            distance = math.sqrt((x[i] - cx) ** 2 + (y[i] - cy) ** 2)
                            if distance < min_distance:
                                min_distance = distance
                                closest_center_idx = idx
                    
                    # Increment dead_list for the closest center
                    if closest_center_idx >= 0 and closest_center_idx < len(dead_list):
                        dead_list[closest_center_idx] += 1
                
                print(f"Processed {len(x)} points from NPZ file")
                print(f"Dead list: {dead_list}")
            else:
                print(f"NPZ file '{npz_path}' does not contain 'x' and 'y' vectors")
        except Exception as e:
            print(f"Error loading NPZ file '{npz_path}': {e}")
    else:
        print(f"NPZ file not found: {npz_path}")
    
    # Initialize list to store modes for each category
    all_list = []
    
    # Process each category
    for category, rows in categorized_points.items():
        # Flatten rows into vectors for distance calculation
        vectors = []
        for row in rows:
            flat_row = []
            for point in row:
                if isinstance(point, tuple) and len(point) == 2:
                    flat_row.extend([point[0], point[1]])
            vectors.append(flat_row)
        
        # Calculate total and distance list if we have enough vectors
        if len(vectors) >= 2:  # Need at least 2 rows for distances
            total, distance_list = calc_total_distances(vectors)
        else:
            total = 0
            distance_list = []
        
        # Count points in each vector (row)
        point_counts = count_points_in_vectors(vectors)
        
        # Find the mode of point counts
        if point_counts:
            mode_count = get_mode_from_sample(point_counts)
            all_list.append(mode_count)
            
            # Adjust total if we have a valid mode and dead count
            if mode_count > 0 and category < len(dead_list):
                denominator = max(1, (mode_count - dead_list[category]))
                adjusted_total = round(0.0051*total / denominator,2)  # Avoid division by zero
                all_totals.append(adjusted_total)
            else:
                all_totals.append(total)  # Use original total if we can't adjust
        else:
            all_list.append(0)
            all_totals.append(total)
            
        all_distance_lists.append(distance_list)
    
    print(f"Mode counts for each category: {all_list}")
    
    # Ensure all distance lists have the same length for CSV output
    max_len = max([len(dl) for dl in all_distance_lists]) if all_distance_lists else 0
    for i in range(len(all_distance_lists)):
        while len(all_distance_lists[i]) < max_len:
            all_distance_lists[i].append(0)  # Pad with zeros
    
    # Save distance lists as a matrix (columns are distance lists)
    with open(matrix_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Transpose the matrix to write rows as columns
        for row in zip(*all_distance_lists):
            writer.writerow(row)
    print(f"Distance matrix saved as '{matrix_file}'")
    
    # Save totals as a column vector
    with open(totals_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        for total in all_totals:
            writer.writerow([total])
    print(f"Totals saved as '{totals_file}'")
    
    # Calculate average of non-zero totals
    non_zero_totals = [total for total in all_totals if total > 0]
    if non_zero_totals:
        average = sum(non_zero_totals) / len(non_zero_totals)
        print(f"Average of non-zero totals: {average:.4f}")
        return average  # Returns the calculated average
    else:
        print("No non-zero totals found.")
        return 0.0  # Returns 0.0 if no non-zero totals exist

def pro_segment(image_path, show_results=False):
    """
    Processes a single image: detects regions, assigns points, calculates average total.
    
    Args:
        image_path: Path to the image file.
        show_results: Whether to display intermediate results (passed to detect_yellow_region).
        
    Returns:
        float: The calculated average total, or 0.0 if processing fails.
    """
    # Detect regions and get cell centers
    result_tuple = detect_yellow_region(image_path, show_results)
    if result_tuple is None:
        print(f"Error detecting yellow region in {image_path}")
        return 0.0, [], 0 # Return tuple with default values on failure
    _, _, _, cell_centers,radius = result_tuple

    # Check if cell centers were found
    if not cell_centers:
        print(f"No cell centers found in {image_path}")
        return 0.0, [], 0 # Return tuple with default values if no centers

    print(f"Number of cell centers: {len(cell_centers)}")
    print(f"Cell center coordinates: {cell_centers}")
    
    # Derive CSV path
    csv_path = image_path.replace(".jpg", ".csv")  # Assume CSV file has the same name as the image
    
    average = 0.0 # Default value if CSV doesn't exist or processing fails
    if os.path.exists(csv_path):
        # Assign points to categories
        categorized_points = assignPoint(csv_path, cell_centers)
        
        # Check if categorization was successful
        if categorized_points:
            # Process the categorized points using csv_path for naming/finding files
            average = process_categorized_points(categorized_points, csv_path, cell_centers) # Correct call
            print(f"Average total for {os.path.basename(image_path)}: {average:.4f}")
        else:
             print(f"Categorization failed for {csv_path}")
    else:
        print(f"CSV file not found: {csv_path}")
        
    return average, cell_centers,radius # Return the calculated average or the default 0.0

def main():
    """
    Main function to execute the image processing and point assignment workflow for a single sample image.
    """
    # 检查命令行参数
    if len(sys.argv) != 2:
        print("使用方法: python DetectHole_Sleep.py <image_path>")
        print("示例: python DetectHole_Sleep.py D:\\fly\\sleep\\test.png")
        return
    
    # 从命令行参数获取图片路径
    image_path = sys.argv[1]
    
    # 检查图片文件是否存在
    if not os.path.exists(image_path):
        print(f"错误: 图片文件不存在: {image_path}")
        return
    
    print(f"处理图片: {image_path}")
    
    # 获取图片所在文件夹
    image_dir = os.path.dirname(image_path)
    
    # 在图片同文件夹下创建sleep文件夹
    sleep_folder = os.path.join(image_dir, "sleep")
    os.makedirs(sleep_folder, exist_ok=True)
    print(f"创建输出文件夹: {sleep_folder}")
    
    # Call pro_segment which handles the detection, assignment, and processing
    #final_average = pro_segment(image_path, show_results=False) 
    
    #print(f"\nProcessing complete for {image_path}.")
    #print(f"Final calculated average total: {final_average:.4f}")

    # Optional: Save the visual results if needed (detect_yellow_region returns them)
    # We need to call detect_yellow_region again if we want to save the images, 
    # or modify pro_segment to return them. Let's call it again for simplicity here.
    result_tuple = detect_yellow_region(image_path)
    if result_tuple:
        result_image, rotated_rect_image, grid_image, cell_centers, radius = result_tuple
        
        # 只保存grid_image到sleep文件夹
        if grid_image is not None:
            grid_output_path = os.path.join(sleep_folder, "grid_image.jpg")
            _, buffer = cv2.imencode(".jpg", grid_image)
            buffer.tofile(grid_output_path)
            print(f"Grid图片已保存到: {grid_output_path}")
        
        # 将cell_centers和radius保存到xlsx文件
        if cell_centers and radius > 0:
            # 创建DataFrame保存cell_centers和radius
            data = {
                'cell_index': list(range(len(cell_centers))),
                'center_x': [center[0] for center in cell_centers],
                'center_y': [center[1] for center in cell_centers],
                'radius': [radius] * len(cell_centers)  # 每个cell使用相同的radius
            }
            
            df = pd.DataFrame(data)
            xlsx_path = os.path.join(sleep_folder, "grid_parameter.xlsx")
            df.to_excel(xlsx_path, index=False)
            print(f"网格参数已保存到: {xlsx_path}")
            print(f"共保存了 {len(cell_centers)} 个细胞中心点，半径为 {radius}")
        else:
            print("警告: 未找到有效的细胞中心点或半径")

if __name__ == "__main__":
    main()
