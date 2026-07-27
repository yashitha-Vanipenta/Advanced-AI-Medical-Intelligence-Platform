import os

def create_output_folder():

    os.makedirs(
        "outputs/heatmaps",
        exist_ok=True
    )


def get_heatmap_name(image_path):

    return os.path.basename(image_path)