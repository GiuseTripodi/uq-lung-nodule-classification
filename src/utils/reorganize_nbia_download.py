import os
import shutil
import pandas as pd
from os.path import join


def reorganize_nbia_download(download_dir):
    """
    Reorganizes the NBIA download structure (flat or by Series UID)
    into the PatientID/SeriesUID structure required by PyLIDC.
    """
    metadata_path = join(download_dir, 'metadata.csv')
    if not os.path.exists(metadata_path):
        print("Metadata file not found. Cannot reorganize data.")
        return

    metadata_df = pd.read_csv(metadata_path)

    print("Starting file reorganization for PyLIDC...")

    # Iterate through all downloaded items (usually contained within subdirectories of download_dir)
    # NBIA usually creates subfolders named after the SeriesInstanceUID

    # Use a dictionary to track the Patient ID and its corresponding Series
    series_map = metadata_df.set_index('SeriesInstanceUID')[['PatientID']].to_dict()['PatientID']

    for series_folder_name in os.listdir(download_dir):
        # Skip the metadata file itself
        if series_folder_name in ['metadata.csv', 'dicom_files']:
            continue

        series_path = join(download_dir, series_folder_name)
        if not os.path.isdir(series_path):
            continue

        # Check if this folder name is a SeriesInstanceUID we recognize
        series_uid = series_folder_name
        if series_uid in series_map:
            patient_id = series_map[series_uid]

            # 1. Define the destination folder: [download_dir] / [PatientID] / [SeriesUID]
            patient_path = join(download_dir, patient_id)
            final_series_path = join(patient_path, series_uid)

            # 2. Create the patient directory if it doesn't exist
            os.makedirs(patient_path, exist_ok=True)

            # 3. Move the Series folder into the Patient folder
            try:
                # Move the entire directory
                shutil.move(series_path, final_series_path)
                print(f"Moved {series_uid} to {patient_path}")
            except Exception as e:
                print(f"Error moving {series_uid}: {e}")

    print("\nReorganization complete. Check the directory structure.")


# --- Execution ---
if __name__ == '__main__':
    import sys
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.utils.reorganize_nbia_download <path/to/tciaDownload>")
    download_dir = sys.argv[1]

    # Run the reorganization after the download is finished
    reorganize_nbia_download(download_dir)

    # Now, set the 'path' in your ~/.pylidcrc file to the absolute path of LUNG-CT/
    print(f"\nACTION REQUIRED: Set 'path' in ~/.pylidcrc to: {os.path.abspath(download_dir)}")