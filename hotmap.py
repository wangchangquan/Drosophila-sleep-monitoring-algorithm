import numpy as np
import pandas as pd
import os
import cv2
import matplotlib.pyplot as plt

def process_hotmap(npz_file_path):
    """
    Process hotmap data from NPZ file and analyze cell center regions.
    
    Args:
        npz_file_path (str): Path to the NPZ file
    """
    # Load NPZ file
    data = np.load(npz_file_path)
    hot_mat = data['hot_mat']
    x = data['x']
    y = data['y']
    cell_centers = data['cell_centers']
    radius = data['radius']
    
    # Load corresponding JPG file
    base_name = os.path.splitext(npz_file_path)[0]
    jpg_path = f"{base_name}.jpg"
    
    # if os.path.exists(jpg_path):
    #     img = cv2.imread(jpg_path)
    #     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
    #     # Draw circles for each cell center
    #     img_with_circles = img_rgb.copy()
    #     for center in cell_centers:
    #         center_y, center_x = int(center[0]), int(center[1])
    #         cv2.circle(img_with_circles, (center_y,center_x), int(radius), (255, 0, 0), 2)
        
    #     # Display the image with circles
    #     plt.figure(figsize=(12, 8))
    #     plt.imshow(img_with_circles)
    #     plt.title('Cell Centers with Radius')
    #     plt.axis('off')
    #     plt.show()
        
    #     # Save the image with circles
    #     output_img_path = f"{base_name}_with_circles.jpg"
    #     cv2.imwrite(output_img_path, cv2.cvtColor(img_with_circles, cv2.COLOR_RGB2BGR))
    #     print(f"Image with circles saved to: {output_img_path}")
    # else:
    #     print(f"Warning: JPG file not found: {jpg_path}")
    
    # Create a copy for processing
    hot_mat_clear = hot_mat.copy()
    
    # Step 1: Clear points around (x,y) coordinates with radius 3
    for i in range(len(x)):
        center_x, center_y = int(y[i]),int(x[i])
        # Create circular mask with radius 3
        h, w = hot_mat_clear.shape
        yy, xx = np.ogrid[:h, :w]
        mask = (yy - center_y)**2 + (xx - center_x)**2 <= 9  # radius^2 = 3^2 = 9
        hot_mat_clear[mask] = 0
    
    # # Visualize hot_mat_clear with cell center circles
    # plt.figure(figsize=(12, 8))
    # plt.imshow(hot_mat_clear, cmap='hot', interpolation='nearest')
    
    # # Draw circles for each cell center on the hot_mat_clear
    # for idx, center in enumerate(cell_centers):
    #     center_y, center_x = center[0], center[1]
    #     circle = plt.Circle((center_x, center_y), radius, fill=False, color='cyan', linewidth=2)
    #     plt.gca().add_patch(circle)
    #     # Add cell number labels
    #     plt.text(center_x, center_y, str(idx + 1), color='white', fontsize=12, 
    #             ha='center', va='center', weight='bold')
    
    # plt.title('Hot Map Clear with Cell Center Circles')
    # plt.colorbar(label='Hot Map Values')
    # plt.axis('equal')
    # plt.show()
    
    # # Save the hot_mat_clear visualization
    # hot_map_img_path = f"{base_name}_hotmap_with_circles.png"
    # plt.savefig(hot_map_img_path, dpi=300, bbox_inches='tight')
    # print(f"Hot map with circles saved to: {hot_map_img_path}")
    
    # Prepare results
    results = []
    
    # Step 2: Process each cell center
    for idx, center in enumerate(cell_centers):
        center_y, center_x = center[1],center[0]  # Note: (y, x) order
        
        # Create circular mask for this cell center
        h, w = hot_mat_clear.shape
        yy, xx = np.ogrid[:h, :w]
        cell_mask = (yy - center_y)**2 + (xx - center_x)**2 <= radius**2
        
        # Get points within this cell's radius
        cell_points = hot_mat_clear[cell_mask]
        cell_y, cell_x = np.where(cell_mask)
        
        # Calculate distances from center for non-zero points
        non_zero_mask = cell_points != 0
        if np.any(non_zero_mask):
            valid_y = cell_y[non_zero_mask]
            valid_x = cell_x[non_zero_mask]
            valid_values = cell_points[non_zero_mask]
            
            distances = np.sqrt((valid_y - center_y)**2 + (valid_x - center_x)**2)
            
            # Classify as near (< 0.75 * radius) or far points
            near_threshold = 0.75 * radius
            near_mask = distances < near_threshold
            
            nearsum = np.sum(valid_values[near_mask])
            farsum = np.sum(valid_values[~near_mask])
            
            total_sum = nearsum + farsum
            if total_sum > 0:
                nearratio = nearsum / total_sum
                farratio = farsum / total_sum
            else:
                nearratio = 0
                farratio = 0
            
            print(f"Cell {idx + 1}: nearsum={nearsum:.4f}, farsum={farsum:.4f}, "
                  f"nearratio={nearratio:.4f}, farratio={farratio:.4f}")
            
            results.append({
                'Cell': idx + 1,
                'nearsum': nearsum,
                'farsum': farsum,
                'nearratio': nearratio,
                'farratio': farratio
            })
        else:
            print(f"Cell {idx + 1}: No valid points found")
            results.append({
                'Cell': idx + 1,
                'nearsum': 0,
                'farsum': 0,
                'nearratio': 0,
                'farratio': 0
            })
    
    # Save results to Excel
    df = pd.DataFrame(results)
    base_name = os.path.splitext(npz_file_path)[0]
    excel_path = f"{base_name}_hot.xlsx"
    df.to_excel(excel_path, index=False)
    print(f"Results saved to: {excel_path}")
    
    return df

# Example usage:
#process_hotmap(r'Z:\fly_data\20250526_1055\02\1\20250526_105537.npz')
