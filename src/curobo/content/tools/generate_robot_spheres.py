# generate_robot_spheres.py
"""
为机器人生成碰撞球体配置文件的工具脚本（最终完善版）
修复了scale解析容错、路径展开、mesh类型检查等问题
"""
import yaml
import trimesh
import numpy as np
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from os.path import isabs
import xml.etree.ElementTree as ET

from curobo.geom.sphere_fit import fit_spheres_to_mesh, SphereFitType
from curobo.util_file import get_assets_path, join_path, load_yaml, write_yaml
from curobo.util.logger import setup_logger, log_info, log_warn

setup_logger("info")


def parse_scale(scale_str: str) -> Tuple[float, float, float]:
    """
    解析URDF中的scale属性，容错处理非标准格式
    
    支持：
    - "1 1 1" (标准格式)
    - "1" (单标量，扩展到三个方向)
    - "1, 1, 1" (逗号分隔)
    - 多余空格/tab
    - 异常情况兜底为(1,1,1)
    
    Args:
        scale_str: scale字符串
        
    Returns:
        Tuple[float, float, float]: (x, y, z)缩放值
    """
    # 替换逗号为空格，然后分割
    parts = [p.strip() for p in scale_str.replace(",", " ").split() if p.strip()]
    
    if len(parts) == 0:
        # 空字符串，返回默认值
        return (1.0, 1.0, 1.0)
    elif len(parts) == 1:
        # 单标量，扩展到三个方向
        v = float(parts[0])
        return (v, v, v)
    elif len(parts) >= 3:
        # 至少3个值，取前3个
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    else:
        # 2个值或其他异常情况，兜底为1
        log_warn(f"  Warning: Invalid scale format '{scale_str}', using default (1, 1, 1)")
        return (1.0, 1.0, 1.0)


def normalize_path(path: str) -> str:
    """
    规范化路径：展开~和环境变量
    
    Args:
        path: 原始路径
        
    Returns:
        规范化后的路径
    """
    return os.path.expandvars(os.path.expanduser(path))


def rpy_to_rotation_matrix(rpy: List[float]) -> np.ndarray:
    """
    将RPY欧拉角转换为旋转矩阵（URDF标准：固定轴顺序）
    
    URDF的 <origin rpy="r p y"> 表示：
    R = Rz(yaw) * Ry(pitch) * Rx(roll)
    
    Args:
        rpy: [roll, pitch, yaw] 弧度值
        
    Returns:
        3x3旋转矩阵
    """
    roll, pitch, yaw = rpy
    
    cos_r, sin_r = np.cos(roll), np.sin(roll)
    cos_p, sin_p = np.cos(pitch), np.sin(pitch)
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    
    # 基础旋转矩阵
    Rx = np.array([
        [1, 0, 0],
        [0, cos_r, -sin_r],
        [0, sin_r, cos_r]
    ])
    
    Ry = np.array([
        [cos_p, 0, sin_p],
        [0, 1, 0],
        [-sin_p, 0, cos_p]
    ])
    
    Rz = np.array([
        [cos_y, -sin_y, 0],
        [sin_y, cos_y, 0],
        [0, 0, 1]
    ])
    
    # URDF标准：R = Rz(yaw) * Ry(pitch) * Rx(roll)
    R = Rz @ Ry @ Rx
    
    return R


def parse_package_path(filename: str, asset_root: str) -> Tuple[Optional[str], List[str]]:
    """
    解析URDF中的package://路径，尝试多种路径策略
    
    支持：
    - package://pkg_name/path/to/file
    - file:///absolute/path
    - file://~/path (展开~)
    - file://$HOME/path (展开环境变量)
    - /absolute/path
    - relative/path
    
    Args:
        filename: URDF中的mesh文件名
        asset_root: 资源根目录
        
    Returns:
        Tuple[有效路径, 尝试过的路径列表]:
        - 如果找到有效路径返回路径，否则返回None
        - 尝试过的所有候选路径列表（用于日志）
    """
    tried_paths = []
    
    # 处理绝对路径
    if isabs(filename):
        normalized = normalize_path(filename)
        tried_paths.append(normalized)
        return normalized if Path(normalized).exists() else None, tried_paths
    
    # 处理package://
    if filename.startswith('package://'):
        path_with_package = filename.replace('package://', '')
        
        # 策略1：去掉package名（asset_root已经指向package根目录）
        parts = path_with_package.split('/', 1)
        if len(parts) > 1:
            path_without_package = parts[1]
            path1 = join_path(asset_root, path_without_package)
            path1_normalized = normalize_path(path1)
            tried_paths.append(path1_normalized)
            if Path(path1_normalized).exists():
                return path1_normalized, tried_paths
        
        # 策略2：保留package名（asset_root指向更高层目录）
        path2 = join_path(asset_root, path_with_package)
        path2_normalized = normalize_path(path2)
        tried_paths.append(path2_normalized)
        if Path(path2_normalized).exists():
            return path2_normalized, tried_paths
        
        # 都不存在，返回None和尝试过的路径
        return None, tried_paths
        
    elif filename.startswith('file://'):
        path = filename.replace('file://', '')
        path_normalized = normalize_path(path)
        tried_paths.append(path_normalized)
        return path_normalized if Path(path_normalized).exists() else None, tried_paths
    
    else:
        # 相对路径
        path = join_path(asset_root, filename)
        path_normalized = normalize_path(path)
        tried_paths.append(path_normalized)
        return path_normalized if Path(path_normalized).exists() else None, tried_paths


def process_mesh(mesh: trimesh.Trimesh, link_name: str) -> Optional[trimesh.Trimesh]:
    """
    预处理mesh：轻量清理和验证（不强制watertight）
    
    Args:
        mesh: 输入的mesh
        link_name: 链接名称（用于日志）
        
    Returns:
        处理后的mesh，如果无效返回None
    """
    try:
        # 如果是Scene，先合并
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        
        # 轻量清理：移除未引用的顶点
        mesh.remove_unreferenced_vertices()
        
        # 检查mesh尺寸（sanity check）
        extents = mesh.extents
        max_extent = np.max(extents)
        
        # 手掌/手指应该在合理范围内（0.01m ~ 0.5m）
        if max_extent > 5.0:
            log_warn(f"  Warning: {link_name} mesh seems too large (max extent: {max_extent:.3f}m)")
            log_warn(f"    This might indicate wrong units (mm instead of m)")
        elif max_extent < 0.001:
            log_warn(f"  Warning: {link_name} mesh seems too small (max extent: {max_extent:.3f}m)")
            log_warn(f"    This might indicate wrong scale")
        
        log_info(f"  Mesh extents: {extents} (max: {max_extent:.3f}m)")
        
        return mesh
        
    except Exception as e:
        log_warn(f"  Failed to process mesh for {link_name}: {e}")
        return None


def create_spheres_from_primitive(
    geom_type: str,
    geom_elem,
    origin_elem,
    link_name: str
) -> List[Dict]:
    """
    从URDF的primitive几何体（box/cylinder/sphere）创建球体
    确保球体不越界（内接策略，保守但安全）
    
    Args:
        geom_type: 几何类型 ('box', 'cylinder', 'sphere')
        geom_elem: geometry元素
        origin_elem: origin元素（用于变换）
        link_name: 链接名称
        
    Returns:
        球体配置列表
    """
    spheres = []
    
    # 获取origin变换
    xyz = [0.0, 0.0, 0.0]
    rpy = [0.0, 0.0, 0.0]
    if origin_elem is not None:
        xyz_str = origin_elem.get('xyz', '0 0 0')
        rpy_str = origin_elem.get('rpy', '0 0 0')
        xyz = [float(x) for x in xyz_str.split()]
        rpy = [float(r) for r in rpy_str.split()]
    
    if geom_type == 'box':
        size_str = geom_elem.get('size', '1 1 1')
        size = [float(s) for s in size_str.split()]
        half_size = [s / 2.0 for s in size]
        
        # Box: 检查长细比，决定用1个还是3个球
        max_size = max(size)
        min_size = min(size)
        aspect_ratio = max_size / min_size if min_size > 0 else 1.0
        
        # 仅当长细比足够大（>2.5）且最大尺寸>0.1m时才用3个球
        if aspect_ratio > 2.5 and max_size > 0.1:
            # 沿最长轴分布3个球
            max_idx = size.index(max_size)
            max_half = half_size[max_idx]
            
            # 使用最小尺寸的一半作为半径（内接，保证不越界）
            radius = min(half_size)
            
            # 球心位置：确保不越界
            # 端部球心距离中心：max_half - radius
            for offset_ratio in [-1.0, 0.0, 1.0]:
                center = [0.0, 0.0, 0.0]
                if abs(offset_ratio) > 0.5:  # 端部球
                    center[max_idx] = offset_ratio * (max_half - radius)
                else:  # 中心球
                    center[max_idx] = 0.0
                
                spheres.append({
                    "center": center,
                    "radius": radius
                })
        else:
            # 使用1个内接球
            radius = min(half_size)
            spheres.append({
                "center": [0.0, 0.0, 0.0],
                "radius": radius
            })
        
    elif geom_type == 'cylinder':
        radius = float(geom_elem.get('radius', '0.05'))
        length = float(geom_elem.get('length', '0.1'))
        half_length = length / 2.0
        
        # Cylinder: 如果长度 <= 2*radius，用1个球；否则用3个球
        if length <= 2.0 * radius:
            # 短圆柱：1个球
            spheres.append({
                "center": [0.0, 0.0, 0.0],
                "radius": radius
            })
        else:
            # 长圆柱：沿轴线分布3个球，确保不越界
            # 端部球心距离中心：half_length - radius
            end_offset = half_length - radius
            for z_offset in [-end_offset, 0.0, end_offset]:
                spheres.append({
                    "center": [0.0, 0.0, z_offset],
                    "radius": radius
                })
        
    elif geom_type == 'sphere':
        radius = float(geom_elem.get('radius', '0.05'))
        spheres.append({
            "center": [0.0, 0.0, 0.0],
            "radius": radius
        })
    
    # 应用origin变换
    if xyz != [0.0, 0.0, 0.0] or rpy != [0.0, 0.0, 0.0]:
        R = rpy_to_rotation_matrix(rpy)
        for sphere in spheres:
            center = np.array(sphere["center"])
            center_transformed = R @ center + np.array(xyz)
            sphere["center"] = center_transformed.tolist()
    
    return spheres


def load_all_geometries_from_link(
    link_elem,
    asset_root: str,
    geom_type: str,  # 'collision' or 'visual'
    mesh_cache: Dict[Tuple[str, Tuple[float, float, float]], trimesh.Trimesh]  # 缓存key: (path, scale)
) -> Tuple[List[trimesh.Trimesh], List[Dict]]:
    """
    从link元素中收集指定类型的所有几何体（mesh和primitive）
    
    Args:
        link_elem: link XML元素
        asset_root: 资源根目录
        geom_type: 几何类型 ('collision' or 'visual')
        mesh_cache: mesh文件缓存字典，key为(path, scale_tuple)
        
    Returns:
        Tuple[meshes, primitive_spheres]:
        - meshes: 所有mesh的列表
        - primitive_spheres: 所有primitive几何体的球体列表
    """
    meshes = []
    primitive_spheres = []
    
    # 收集该类型的所有几何体
    for geom in link_elem.findall(geom_type):
        geometry = geom.find('geometry')
        if geometry is None:
            continue
        
        origin = geom.find('origin')
        
        # 检查mesh
        mesh_elem = geometry.find('mesh')
        if mesh_elem is not None:
            filename = mesh_elem.get('filename')
            if filename:
                mesh_path, tried_paths = parse_package_path(filename, asset_root)
                
                if mesh_path and Path(mesh_path).exists():
                    # 解析scale（容错处理）
                    scale_str = mesh_elem.get('scale', '1 1 1')
                    scale = parse_scale(scale_str)
                    
                    # 缓存key包含path和scale
                    cache_key = (mesh_path, scale)
                    
                    # 检查缓存
                    if cache_key in mesh_cache:
                        mesh = mesh_cache[cache_key]
                    else:
                        try:
                            # 加载mesh（强制为mesh类型）
                            mesh = trimesh.load(mesh_path, force='mesh')
                            
                            # 类型检查（双重保险）
                            if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
                                log_warn(f"  Unsupported mesh type: {type(mesh)} for {mesh_path}, skipping")
                                continue
                            
                            # 处理trimesh.Scene
                            if isinstance(mesh, trimesh.Scene):
                                mesh = mesh.dump(concatenate=True)
                            
                            # 应用scale（在缓存前应用）
                            if scale != (1.0, 1.0, 1.0):
                                scale_matrix = np.eye(4)
                                scale_matrix[0, 0] = scale[0]
                                scale_matrix[1, 1] = scale[1]
                                scale_matrix[2, 2] = scale[2]
                                mesh.apply_transform(scale_matrix)
                            
                            # 缓存mesh（应用scale后）
                            mesh_cache[cache_key] = mesh
                            
                        except Exception as e:
                            log_warn(f"  Failed to load mesh {mesh_path}: {e}")
                            continue
                    
                    # 应用origin变换（创建副本避免修改缓存）
                    mesh_transformed = mesh.copy()
                    if origin is not None:
                        xyz_str = origin.get('xyz', '0 0 0')
                        rpy_str = origin.get('rpy', '0 0 0')
                        
                        xyz = [float(x) for x in xyz_str.split()]
                        rpy = [float(r) for r in rpy_str.split()]
                        
                        R = rpy_to_rotation_matrix(rpy)
                        transform = np.eye(4)
                        transform[:3, :3] = R
                        transform[:3, 3] = xyz
                        
                        mesh_transformed.apply_transform(transform)
                    
                    meshes.append(mesh_transformed)
                    log_info(f"  Loaded {geom_type} mesh: {filename} (scale: {scale})")
                else:
                    log_warn(f"  Mesh file not found: {filename}")
                    log_warn(f"    Tried paths: {tried_paths}")
        
        # 检查primitive几何体
        box_elem = geometry.find('box')
        if box_elem is not None:
            spheres = create_spheres_from_primitive('box', box_elem, origin, link_elem.get('name'))
            primitive_spheres.extend(spheres)
            continue
        
        cylinder_elem = geometry.find('cylinder')
        if cylinder_elem is not None:
            spheres = create_spheres_from_primitive('cylinder', cylinder_elem, origin, link_elem.get('name'))
            primitive_spheres.extend(spheres)
            continue
        
        sphere_elem = geometry.find('sphere')
        if sphere_elem is not None:
            spheres = create_spheres_from_primitive('sphere', sphere_elem, origin, link_elem.get('name'))
            primitive_spheres.extend(spheres)
            continue
    
    return meshes, primitive_spheres


def load_geometry_from_urdf_link(
    link_elem,
    asset_root: str,
    prefer_collision: bool = True,
    mesh_cache: Dict[Tuple[str, Tuple[float, float, float]], trimesh.Trimesh] = None
) -> Tuple[Optional[trimesh.Trimesh], List[Dict]]:
    """
    从link元素中加载所有几何体（mesh或primitive）
    
    策略：
    1. 如果prefer_collision=True：先收集所有collision几何，如果为空再收集visual
    2. 返回(mesh, primitive_spheres)，由主循环决定使用哪个
    
    Args:
        link_elem: link XML元素
        asset_root: 资源根目录
        prefer_collision: 如果True，优先使用collision，否则使用visual
        mesh_cache: mesh文件缓存字典
        
    Returns:
        Tuple[mesh, primitive_spheres]:
        - mesh: 如果有mesh则返回合并后的trimesh.Trimesh，否则None
        - primitive_spheres: primitive几何体的球体列表
    """
    if mesh_cache is None:
        mesh_cache = {}
    
    # 根据prefer_collision决定优先级
    if prefer_collision:
        # 先收集collision
        collision_meshes, collision_primitives = load_all_geometries_from_link(
            link_elem, asset_root, 'collision', mesh_cache
        )
        
        if collision_meshes or collision_primitives:
            # 有collision几何，使用collision
            mesh = None
            if collision_meshes:
                if len(collision_meshes) == 1:
                    mesh = collision_meshes[0]
                else:
                    mesh = trimesh.util.concatenate(collision_meshes)
            return mesh, collision_primitives
        
        # collision为空，fallback到visual
        visual_meshes, visual_primitives = load_all_geometries_from_link(
            link_elem, asset_root, 'visual', mesh_cache
        )
        
        mesh = None
        if visual_meshes:
            if len(visual_meshes) == 1:
                mesh = visual_meshes[0]
            else:
                mesh = trimesh.util.concatenate(visual_meshes)
        return mesh, visual_primitives
    
    else:
        # 先收集visual
        visual_meshes, visual_primitives = load_all_geometries_from_link(
            link_elem, asset_root, 'visual', mesh_cache
        )
        
        if visual_meshes or visual_primitives:
            mesh = None
            if visual_meshes:
                if len(visual_meshes) == 1:
                    mesh = visual_meshes[0]
                else:
                    mesh = trimesh.util.concatenate(visual_meshes)
            return mesh, visual_primitives
        
        # visual为空，fallback到collision
        collision_meshes, collision_primitives = load_all_geometries_from_link(
            link_elem, asset_root, 'collision', mesh_cache
        )
        
        mesh = None
        if collision_meshes:
            if len(collision_meshes) == 1:
                mesh = collision_meshes[0]
            else:
                mesh = trimesh.util.concatenate(collision_meshes)
        return mesh, collision_primitives


def get_default_sphere_count(link_name: str) -> int:
    """
    根据链接名称智能推断默认球体数量
    
    Args:
        link_name: 链接名称
        
    Returns:
        建议的球体数量
    """
    link_lower = link_name.lower()
    
    # 手掌/手掌相关
    if 'palm' in link_lower:
        return 12
    
    # 手指相关
    if 'distal' in link_lower or 'tip' in link_lower:
        return 2
    elif 'middle' in link_lower:
        return 3
    elif 'proximal' in link_lower or 'finger' in link_lower:
        return 4
    
    # 机械臂相关
    if 'forearm' in link_lower or 'wrist' in link_lower:
        return 3
    elif 'upper_arm' in link_lower or 'shoulder' in link_lower or 'elbow' in link_lower:
        return 4
    elif link_lower.startswith('link_') or 'joint' in link_lower:
        return 3  # 通用机械臂link用较少球体
    
    # 其他（默认）
    return 5


def generate_spheres_for_link(
    mesh: trimesh.Trimesh,
    link_name: str,
    n_spheres: int = None,
    surface_sphere_radius: float = 0.01,
    fit_type: SphereFitType = SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE,
) -> List[Dict]:
    """
    为单个链接生成球体配置
    
    Args:
        mesh: 链接的mesh
        link_name: 链接名称
        n_spheres: 球体数量（如果None则自动推断）
        surface_sphere_radius: 表面球体半径
        fit_type: 拟合类型
        
    Returns:
        List[Dict]: 球体配置列表
    """
    # 预处理mesh
    mesh = process_mesh(mesh, link_name)
    if mesh is None:
        return []
    
    # 自动推断球体数量
    if n_spheres is None:
        n_spheres = get_default_sphere_count(link_name)
    
    try:
        # 拟合球体
        pts, radii = fit_spheres_to_mesh(
            mesh,
            n_spheres=n_spheres,
            surface_sphere_radius=surface_sphere_radius,
            fit_type=fit_type,
        )
        
        # 转换为配置格式
        spheres = []
        for i in range(len(pts)):
            spheres.append({
                "center": pts[i].tolist(),
                "radius": float(radii[i])
            })
        
        log_info(f"  Generated {len(spheres)} spheres for {link_name}")
        return spheres
        
    except Exception as e:
        log_warn(f"  Failed to generate spheres for {link_name}: {e}")
        return []


def print_sphere_statistics(collision_spheres: Dict[str, List[Dict]]):
    """
    打印球体统计信息，用于快速发现异常
    
    Args:
        collision_spheres: 球体配置字典
    """
    log_info("\n" + "="*60)
    log_info("Sphere Statistics:")
    log_info("="*60)
    
    for link_name, spheres in collision_spheres.items():
        if not spheres:
            continue
        
        radii = [s["radius"] for s in spheres]
        centers = np.array([s["center"] for s in spheres])
        
        min_radius = min(radii)
        max_radius = max(radii)
        mean_radius = np.mean(radii)
        
        center_min = centers.min(axis=0)
        center_max = centers.max(axis=0)
        center_range = center_max - center_min
        
        log_info(f"\n{link_name}:")
        log_info(f"  Number of spheres: {len(spheres)}")
        log_info(f"  Radius: min={min_radius:.4f}m, max={max_radius:.4f}m, mean={mean_radius:.4f}m")
        log_info(f"  Center range: [{center_min[0]:.3f}, {center_min[1]:.3f}, {center_min[2]:.3f}] to "
                f"[{center_max[0]:.3f}, {center_max[1]:.3f}, {center_max[2]:.3f}]")
        log_info(f"  Center span: [{center_range[0]:.3f}, {center_range[1]:.3f}, {center_range[2]:.3f}]")
        
        # 检查异常
        if max_radius > 0.3:
            log_warn(f"  WARNING: Very large radius detected!")
        if min_radius < 1e-6:
            log_warn(f"  WARNING: Very small radius detected!")
        if np.any(center_range > 1.0):
            log_warn(f"  WARNING: Very large center span detected!")


def visualize_spheres(mesh: trimesh.Trimesh, spheres: List[Dict], output_path: str):
    """
    可视化mesh和球体（使用trimesh，输出GLB格式）
    
    Args:
        mesh: 原始mesh
        spheres: 球体配置列表
        output_path: 输出文件路径（建议使用.glb扩展名）
    """
    try:
        # 创建trimesh场景
        scene = trimesh.Scene()
        
        # 添加原始mesh
        scene.add_geometry(mesh, geom_name="mesh")
        
        # 为每个球体创建icosphere并添加到场景
        for i, sphere in enumerate(spheres):
            center = np.array(sphere["center"])
            radius = sphere["radius"]
            
            # 创建icosphere（细分级别2，足够平滑）
            sphere_mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)
            sphere_mesh.apply_translation(center)
            
            scene.add_geometry(sphere_mesh, geom_name=f"sphere_{i}")
        
        # 导出场景（GLB格式更稳定）
        scene.export(output_path)
        log_info(f"  Visualization saved to: {output_path}")
        
    except Exception as e:
        log_warn(f"  Failed to create visualization: {e}")


def generate_spheres_config(
    robot_config_file: str,
    output_file: str,
    n_spheres_per_link: Optional[int] = None,
    surface_sphere_radius: float = 0.01,
    fit_type: SphereFitType = SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE,
    link_sphere_counts: Optional[Dict[str, int]] = None,
    prefer_collision: bool = True,
    prefer_primitive: bool = False,
    visualize: bool = False,
    visualize_output_dir: Optional[str] = None,
):
    """
    为机器人生成完整的spheres配置文件
    
    Args:
        robot_config_file: 机器人配置文件路径（相对于configs/robot/）
        output_file: 输出文件路径
        n_spheres_per_link: 每个链接的默认球体数量（None则自动推断）
        surface_sphere_radius: 表面球体半径（米）
        fit_type: 拟合类型
        link_sphere_counts: 为特定链接指定球体数量
        prefer_collision: 如果True，优先使用collision mesh
        prefer_primitive: 如果True，优先使用primitive，否则优先使用mesh
        visualize: 是否生成可视化文件
        visualize_output_dir: 可视化文件输出目录
    """
    from curobo.util_file import get_robot_configs_path
    
    # 创建输出目录
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if visualize and visualize_output_dir:
        Path(visualize_output_dir).mkdir(parents=True, exist_ok=True)
    
    # 加载机器人配置
    #robot_config_path = join_path(get_robot_configs_path(), robot_config_file)
    #robot_data = load_yaml(robot_config_path)
    
    robot_config_file_path = Path(robot_config_file)
    if robot_config_file_path.is_absolute():
    	robot_config_path = str(robot_config_file_path)
    else:
    	robot_config_path = join_path(get_robot_configs_path(), robot_config_file)
    
    robot_config_path = normalize_path(robot_config_path)
    
    robot_data = load_yaml(robot_config_path)
    
    robot_cfg = robot_data["robot_cfg"]
    kinematics_cfg = robot_cfg["kinematics"]
    
    # 获取URDF路径和资源路径
    urdf_path = join_path(get_assets_path(), kinematics_cfg["urdf_path"])
    asset_root = join_path(get_assets_path(), kinematics_cfg.get("asset_root_path", ""))
    
    log_info(f"URDF path: {urdf_path}")
    log_info(f"Asset root: {asset_root}")
    
    # 解析URDF一次（性能优化）
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    
    # 构建link映射（避免重复查找）
    link_map = {link.get('name'): link for link in root.findall('link')}
    
    # 获取碰撞链接名称
    collision_link_names = kinematics_cfg.get("collision_link_names", [])
    
    if not collision_link_names:
        log_warn("No collision_link_names found in config, using all links from URDF...")
        collision_link_names = list(link_map.keys())
        log_info(f"Found {len(collision_link_names)} links in URDF")
    
    log_info(f"Processing {len(collision_link_names)} links...")
    
    # Mesh缓存（key: (path, scale_tuple)）
    mesh_cache: Dict[Tuple[str, Tuple[float, float, float]], trimesh.Trimesh] = {}
    
    # 生成spheres配置
    collision_spheres = {}
    failed_links = []
    
    for link_name in collision_link_names:
        log_info(f"\nProcessing link: {link_name}")
        
        # 获取link元素
        link_elem = link_map.get(link_name)
        if link_elem is None:
            log_warn(f"  Link {link_name} not found in URDF, skipping")
            failed_links.append(link_name)
            continue
        
        # 确定该链接的球体数量
        if link_sphere_counts and link_name in link_sphere_counts:
            n_spheres = link_sphere_counts[link_name]
        elif n_spheres_per_link is not None:
            n_spheres = n_spheres_per_link
        else:
            n_spheres = get_default_sphere_count(link_name)
        
        # 加载几何体（mesh或primitive）
        mesh, primitive_spheres = load_geometry_from_urdf_link(
            link_elem,
            asset_root,
            prefer_collision=prefer_collision,
            mesh_cache=mesh_cache
        )
        
        spheres = []
        
        # 根据prefer_primitive决定使用哪个（主循环决定策略）
        if prefer_primitive and primitive_spheres:
            # 优先使用primitive
            spheres.extend(primitive_spheres)
            log_info(f"  Using {len(primitive_spheres)} primitive spheres")
        elif mesh is not None:
            # 优先使用mesh拟合
            mesh_spheres = generate_spheres_for_link(
                mesh,
                link_name,
                n_spheres=n_spheres,
                surface_sphere_radius=surface_sphere_radius,
                fit_type=fit_type,
            )
            spheres.extend(mesh_spheres)
            
            # 可视化（可选）
            if visualize and visualize_output_dir:
                vis_path = join_path(visualize_output_dir, f"{link_name}_spheres.glb")
                visualize_spheres(mesh, mesh_spheres, vis_path)
        elif primitive_spheres:
            # fallback到primitive
            spheres.extend(primitive_spheres)
            log_info(f"  Using {len(primitive_spheres)} primitive spheres (fallback)")
        
        if spheres:
            collision_spheres[link_name] = spheres
        else:
            log_warn(f"  No geometry found for {link_name}, skipping")
            failed_links.append(link_name)
    
    # 打印统计信息
    print_sphere_statistics(collision_spheres)
    
    # 保存配置文件
    output_dict = {
        "collision_spheres": collision_spheres
    }
    
    write_yaml(output_dict, output_file)
    
    # 输出总结
    log_info("\n" + "="*60)
    log_info(f"Spheres configuration saved to: {output_file}")
    log_info(f"Successfully generated spheres for {len(collision_spheres)} links")
    if failed_links:
        log_warn(f"Failed to generate spheres for {len(failed_links)} links: {failed_links}")
    log_info(f"Mesh cache size: {len(mesh_cache)} unique (path, scale) combinations")
    log_info("="*60)


if __name__ == "__main__":
    # 使用示例
    from curobo.geom.sphere_fit import SphereFitType
    
    generate_spheres_config(
        robot_config_file="/home/enzo/enze/dexgrabodqp/BODex/src/curobo/content/configs/robot_new/pudu_hand.yml",
        output_file="/home/enzo/enze/dexgrabodqp/BODex/src/curobo/content/pudu_right_spheres/pudu_hand_auto.yml",
        n_spheres_per_link=None,  # None表示自动推断
        surface_sphere_radius=0.01,
        fit_type=SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE,
        link_sphere_counts={
            "rh_palm": 15,
            "rh_ffdistal": 2,
        },
        prefer_collision=True,
        prefer_primitive=False,  # False表示优先使用mesh（更精确）
        visualize=True,
        visualize_output_dir="/home/enzo/enze/dexgrabodqp/BODex/src/curobo/content/pudu_right_spheres/viz",
    )
