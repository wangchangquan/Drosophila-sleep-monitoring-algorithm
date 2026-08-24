import os
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

def run_analysis(folder_path, script_dir):
    print(f"Processing folder: {folder_path}")
    subprocess.run(['python', 'AnlySleep_v3.py', folder_path], cwd=script_dir)

def main():
    parser = argparse.ArgumentParser(description="Find folders with 3 dots in their name.")
    parser.add_argument("path", help="Input directory path")
    args = parser.parse_args()
    
    input_path = os.path.abspath(args.path)
    pro_list = []
    
    if not os.path.exists(input_path):
        print(f"Path does not exist: {input_path}")
        return

    # Check the input folder itself
    # Ensure no trailing slash for basename to work correctly on folders
    check_path = input_path.rstrip(os.sep)
    folder_name = os.path.basename(check_path)
    
    if folder_name.count('.') == 3:
        pro_list.append(input_path)
    else:
        # Search subdirectories
        for root, dirs, files in os.walk(input_path):
            for dir_name in dirs:
                if dir_name.count('.') == 3:
                    full_path = os.path.join(root, dir_name)
                    pro_list.append(full_path)
    
    print(pro_list)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    # anly_sleep_script = os.path.join(script_dir, 'AnlySleep.py') # Not used directly in subprocess call, relies on cwd

    with ThreadPoolExecutor(max_workers=6) as executor:
        for folder_path in pro_list:
            executor.submit(run_analysis, folder_path, script_dir)


if __name__ == "__main__":
    main()
