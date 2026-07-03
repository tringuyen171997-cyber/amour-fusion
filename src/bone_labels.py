"""Canonical Vietnamese names for the nine bone-tumour classes."""

BONE_CLASS_NAMES_VI = {
    0: "Nang xương đơn độc",
    1: "U xơ xương",
    2: "U màng sụn xương",
    3: "Đa u màng sụn xương di truyền",
    4: "U màng sụn hoạt dịch khớp",
    5: "U tế bào khổng lồ xương",
    6: "Ung thư xương (Osteosarcoma)",
    7: "Khối u xương lành tính khác",
    8: "Khối u xương ác tính khác / Tổn thương choán chỗ",
}


def bone_class_name(label):
    label = int(label)
    if label not in BONE_CLASS_NAMES_VI:
        raise ValueError(f"Unknown bone class {label}; expected 0..8")
    return BONE_CLASS_NAMES_VI[label]
