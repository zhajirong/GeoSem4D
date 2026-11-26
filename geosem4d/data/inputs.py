"""Current/history frame tensor contract for the complete GeoSem4D model."""

TENSOR_KEYS = ('img', 'camera2ego', 'lidar2ego', 'lidar2camera', 'lidar2image',
               'camera_intrinsics', 'camera2lidar', 'img_aug_matrix',
               'lidar_aug_matrix', 'vggt_depth', 'vggt_points', 'vggt_conf',
               'vggt_image_shapes', 'qwen_features', 'qwen_vehicle_prior',
               'qwen_3d_prior', 'qwen_3d_hybrid_prior', 'qwen_image_shapes')
FOUNDATION_KEYS = TENSOR_KEYS[9:]


def camera_args(data):
    return (data['img'], data['points'], data['camera2ego'], data['lidar2ego'],
            data['lidar2camera'], data['lidar2image'], data['camera_intrinsics'],
            data['camera2lidar'], data['img_aug_matrix'], data['lidar_aug_matrix'],
            data['metas'])
