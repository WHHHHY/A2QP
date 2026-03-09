import os
import shutil
from glob import glob
from batchgenerators.utilities.file_and_folder_operations import maybe_mkdir_p
from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw

def convert_selfData(data_path: str, nnunet_dataset_id: int = 101):
    ""
    task_name = "Saros_segmentation"
    foldername = f"Dataset{nnunet_dataset_id:03d}_{task_name}"
    out_base = os.path.join(nnUNet_raw, foldername)
    print("==> Output directory:", out_base)

    imagesTr_dir = os.path.join(out_base, "imagesTr")
    imagesTs_dir = os.path.join(out_base, "imagesTs")
    labelsTr_dir = os.path.join(out_base, "labelsTr")
    maybe_mkdir_p(imagesTr_dir)
    maybe_mkdir_p(imagesTs_dir)
    maybe_mkdir_p(labelsTr_dir)

    train_img_list  = sorted(glob(os.path.join(data_path, "imagesTr", "*.nii.gz")))
    train_mask_list = sorted(glob(os.path.join(data_path, "labelsTr", "*.nii.gz")))
    test_img_list   = sorted(glob(os.path.join(data_path, "imagesTs", "*.nii.gz")))

    print(f"Found training images (imagesTr): {len(train_img_list)}")
    print(f"Found training labels (labelsTr): {len(train_mask_list)}")
    print(f"Found test images (imagesTs): {len(test_img_list)}")

    if len(train_img_list) != len(train_mask_list):
        raise RuntimeError(
            f"Training image/label count mismatch: {len(train_img_list)} vs {len(train_mask_list)}"
        )

    for i, src_img in enumerate(train_img_list):
        basename = os.path.basename(src_img)                          # e.g. "case01.nii.gz"
        name_no_gz, _ = os.path.splitext(basename)                    # => ("case01.nii", ".gz")
        tr_name, _    = os.path.splitext(name_no_gz)                  # => ("case01", ".nii")

        dst_img = os.path.join(imagesTr_dir, f"{tr_name}_0000.nii.gz")
        src_mask = train_mask_list[i]
        dst_mask = os.path.join(labelsTr_dir, f"{tr_name}.nii.gz")

        try:
            print(f"[Train {i+1}/{len(train_img_list)}] Copy image: {src_img} -> {dst_img}")
            shutil.copy(src_img, dst_img)
            print(f"[Train {i+1}/{len(train_img_list)}] Copy label: {src_mask} -> {dst_mask}")
            shutil.copy(src_mask, dst_mask)
        except Exception as e:
            print(f"Copy failed (train index={i}):", e)

    for i, src_test in enumerate(test_img_list):
        basename = os.path.basename(src_test)
        name_no_gz, _ = os.path.splitext(basename)
        tr_name, _    = os.path.splitext(name_no_gz)  # "case101"
        dst_test = os.path.join(imagesTs_dir, f"{tr_name}_0000.nii.gz")
        try:
            print(f"[Test  {i+1}/{len(test_img_list)}] Copy image: {src_test} -> {dst_test}")
            shutil.copy(src_test, dst_test)
        except Exception as e:
            print(f"Copy failed (test index={i}):", e)

    label_dict = {
        "background": 0,
        "Subcutaneous Tissue": 1,
        "Muscle": 2,
        "Abdominal Cavity": 3,
        "Thoracic Cavity": 4,
        "Bones": 5,
        "Parotid Glands": 6,
        "Pericardium": 7,
        "Breast Implant": 8,
        "Mediastinum": 9,
        "Brain": 10,
        "Spinal Cord": 11,
        "Thyroid Glands": 12,
        "Submandibular Glands": 13
    }

    generate_dataset_json(
        out_base,
        {0: "CT"},
        labels=label_dict,
        num_training_cases=len(train_img_list),
        file_ending=".nii.gz",
        dataset_name=task_name,
        reference="Private data no reference",
        release="Private data no public link",
        overwrite_image_reader_writer="NibabelIOWithReorient",
        description="This is a private dataset, don't provide data description."
    )
    print("dataset.json generated at:", os.path.join(out_base, "dataset.json"))


if __name__ == "__main__":
    convert_selfData("/root/autodl-tmp/hongyang/PMFSNet/datasets/nnUNET_raw", 300)
