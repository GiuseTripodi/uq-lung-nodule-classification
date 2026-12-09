from monai.transforms import ScaleIntensityd, Resized, ToTensord, Compose


def build_transforms(spatial_size):
    transform_list = [ScaleIntensityd(keys=["image"])]
    if spatial_size:
        transform_list.append(Resized(keys=["image"], spatial_size=spatial_size))
    transform_list.append(ToTensord(keys=["image", "label"]))
    return Compose(transform_list)
