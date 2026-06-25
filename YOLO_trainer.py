from ultralytics import YOLO
import os
import re
import shutil
from pathlib import Path
from ruamel.yaml import YAML
import cv2

def split_and_copy_files(subfolder_name):
    """Handles splitting for either 'images' or 'labels'"""
    current_source = source_dir / subfolder_name / "train"
    if not current_source.exists():
        return

    # [batch_number]_capture_[image_number]
    file_pattern = re.compile(r"(\d+)_capture_(\d+)")

    for file_path in current_source.iterdir():
        if file_path.is_file():
            match = file_pattern.search(file_path.name)

            if match:
                image_number = int(match.group(2))

                # Untrained ranges: 146-150 and 241-251
                if (146 <= image_number <= 150) or (241 <= image_number <= 251):
                    dest_dir = untrained_test_dir / subfolder_name
                    dest_dir.mkdir(parents=True, exist_ok=True)

                    dest_file = dest_dir / file_path.name
                    if not dest_file.exists():
                        shutil.copy2(str(file_path), str(dest_file))
                    continue

                # Train vs Val split (divisible by 5 -> val/test)
                if image_number % 5 == 0:
                    dest_dir = test_dir / subfolder_name
                else:
                    dest_dir = train_dir / subfolder_name

                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_file_path = dest_dir / file_path.name

                if not dest_file_path.exists():
                    try:
                        shutil.copy2(str(file_path), str(dest_file_path))
                        print(f"Copied {file_path.name} to {dest_dir.relative_to(YOLO_dir)}")
                    except Exception as e:
                        print(f"Error copying {file_path.name}: {e}")

def create_file_structure():
    print("Processing images...")
    split_and_copy_files("images")
    print("Processing labels...")
    split_and_copy_files("labels")

def move_and_update_yaml(source_yaml, dest_folder):
    yaml = YAML()
    yaml.preserve_quotes = True  
    
    try:
        with open(source_yaml, 'r') as file:
            data = yaml.load(file)
    except FileNotFoundError:
        print(f"Error: {source_yaml} not found.")
        return
    
    # FIX: Use the explicit, absolute path of the YOLO folder
    # This overrides the global COMP7029 settings completely
    data['path'] = dest_folder.absolute().as_posix()
    data['train'] = "train/images"
    data['val'] = "test/images"

    dest_folder.mkdir(parents=True, exist_ok=True)
    dest_yaml_path = dest_folder / "data_config.yaml"

    with open(dest_yaml_path, 'w') as file:
        yaml.dump(data, file)
    
    print(f"Successfully configured and saved configuration to: {dest_yaml_path}")

def yolo_train():
    model_detect = YOLO("yolo26s-seg.pt")
    model_orient = YOLO("yolo26s-obb.pt")

    results_detect = model_detect.train(data = "./YOLO/data_config.yaml", epochs = 100, batch=8,augment=True,name="detect")
    results_orient = model_orient.train(data = "./YOLO/data_config.yaml", epochs = 100, batch=8,augment=True,name="orient")

    metrics_detect = results_detect.val(data="./YOLO/data_config.yaml")
    metrics_orient = results_orient.val(data="./YOLO/data_config.yaml")

def yolo_bench(model):
    images_dir = Path("./YOLO/untrained_test/images")
    vals = [146,147,148,149,150,241,242,243,244,245,246,247,248,249,250,251]

    for j in vals:
        matches = list(images_dir.glob(f"*_capture_0{j}.jpg"))
        print(matches)
        if not matches:
            print(f"Warning: no file found for capture {j}")
            continue
        filename = str(matches[0])

        results = model.predict(filename)

        for r in results:
            if r.masks is not None:
                im_bgr = r.plot(masks=True, boxes=False)
            else:
                im_bgr = r.plot()

            window_name = f"Prediction for Image {j}"
            cv2.imshow(window_name, im_bgr)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
def main(do_train):
    global source_dir,YOLO_dir,train_dir,test_dir,untrained_test_dir
    source_dir= Path("./Cranfield_Image_Dataset_Batch_1")
    YOLO_dir = Path("./YOLO")
    train_dir = Path("./YOLO/train")
    test_dir = Path("./YOLO/test")
    untrained_test_dir = Path("./YOLO/untrained_test")
    create_file_structure()
    source_dir= Path("./Cranfield_Image_Dataset_Batch_2")
    create_file_structure()
    move_and_update_yaml(source_dir/"data_config.yaml",YOLO_dir)
    if do_train == 1:
        yolo_train()
    else:
        yolo_bench(YOLO("./runs/segment/detect/weights/best.pt"))
        yolo_bench(YOLO("./runs/obb/orient/weights/best.pt"))

if __name__ == "__main__":
    import sys
    cam = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    main(cam)