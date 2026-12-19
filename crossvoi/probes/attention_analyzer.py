#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inspect a saved attention pickle: heatmaps and per-OR attention profiles.

WHY THIS EXISTS
---------------
``extract_self_attention.py`` / ``extract_cross_attention.py`` write tidy CSVs
with one aggregated score per residue position, which is what downstream
statistics need. Sometimes the raw attention tensors are needed instead: to see
the full ``position x position`` attention map of one sample, or to aggregate a
whole protein's attention profile in one pass. This tool reads the pickle that
``extract_*.py`` persists (``attention_weights/*.pkl``) and provides both.

WHEN TO RUN IT
---------------
Ad-hoc analysis and figure preparation, after a model has been trained and its
attention dumped. Not needed for training or for the standard CSV pipeline.

WHAT IT CAN DO
--------------
* ``--save_heatmap``: plot the residue-by-residue self/cross-attention heatmap
  for one sample and save it as an image.
* ``--save_or_sums``: aggregate attention across all samples in the pickle and
  write one score per OR, batched to keep memory bounded.
* Load only the first ``--max_samples`` records (``--low_memory``) when the
  pickle is too large to hold comfortably in RAM.

INPUT
-----
A pickle written by the attention extraction scripts, containing an
``attention_scores_dict`` (per-sample scores) and optionally
``attention_weights`` (raw tensors). If ``--feature_file`` is given, the OR
feature matrix is used to build masks so that padded positions (zeros) are
excluded from the aggregation and heatmap.
NOTE
----
``attention_weights`` in the pickle holds only the **last batch** of samples,
not the full dataset — a limitation of how the tensors were originally dumped.
Use ``attention_scores_dict`` for per-sample numbers, and the raw weights only
for shape/introspection and last-batch visualisation.

USAGE
-----
    # heatmap for the first sample of a dump
    python3 tools/attention_analyzer.py \\
        --attention_file attention_weights/full100_hOR_attention_scores.pkl \\
        --save_heatmap attention_weights/hOR_heatmap.png \\
        --sample_index 0

    # one aggregated score per OR over all samples (batched, low memory)
    python3 tools/attention_analyzer.py \\
        --attention_file attention_weights/full100_hOR_attention_scores.pkl \\
        --save_or_sums attention_weights/hOR_or_sums.csv \\
        --low_memory --batch_size 100

Dependencies: numpy, pandas, matplotlib, seaborn.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from crossvoi.core.schema import build_manifest, write_manifest


class AttentionAnalyzer:
    def __init__(self, attention_file, max_samples=None, feature_file_path=None):
        """Create an analyzer bound to one attention pickle.

        Args:
            attention_file: path to the ``.pkl`` dump written by the extraction
                scripts.
            max_samples: keep only the first N samples, or ``None`` for all of
                them. Used to cap memory on large dumps.
            feature_file_path: optional OR feature file. When given, zero rows of
                the feature matrix are treated as padding and excluded from the
                aggregation and heatmap.
        """
        self.attention_file = attention_file
        self.feature_file_path = feature_file_path
        self.attention_matrices = None
        self.voc_names = None
        self.or_names = None
        self.raw_attention_weights = None
        self.or_masks = {}  # 存储每个OR的掩码，True表示非零特征向量位置
        self.max_samples = max_samples
        self.data_loaded = False  # 标记数据是否已加载
        self.data_keys = None  # 存储数据键，用于延迟加载
        self.raw_data = None  # 存储原始数据引用
        
        # 加载OR掩码
        if feature_file_path:
            self._load_or_masks(feature_file_path)
            
        self._initialize_data_structure()  # 只初始化数据结构，不加载具体数据
        
    def _initialize_data_structure(self):
        """初始化数据结构但不加载完整数据"""
        if not os.path.exists(self.attention_file):
            raise FileNotFoundError(f"注意力分数文件未找到: {self.attention_file}")
        
        # 只支持pickle格式
        import pickle
        with open(self.attention_file, 'rb') as f:
            self.raw_data = pickle.load(f)
        
        # 获取数据字典键
        attention_scores_dict = self.raw_data.get('attention_scores_dict', self.raw_data)
        
        # 保存数据键用于后续按需加载
        if isinstance(attention_scores_dict, dict):
            self.data_keys = list(attention_scores_dict.keys())
            # 如果设置了最大样本数，截断数据键列表
            if self.max_samples is not None:
                self.data_keys = self.data_keys[:self.max_samples]
        
        # 尝试获取raw_attention_weights，但不立即处理
        if 'attention_weights' in self.raw_data:
            self.raw_attention_weights = self.raw_data['attention_weights']
        elif 'raw_attention_weights' in self.raw_data:
            self.raw_attention_weights = self.raw_data['raw_attention_weights']
            
        # 预分配数组空间，但不填充实际数据
        self.voc_names = np.empty(len(self.data_keys) if self.data_keys else 0, dtype=object)
        self.or_names = np.empty(len(self.data_keys) if self.data_keys else 0, dtype=object)
        self.attention_matrices = np.empty(len(self.data_keys) if self.data_keys else 0, dtype=object)
        self.data_loaded = False
        
    def _lazy_load_data(self):
        """延迟加载数据，只在需要时加载"""
        if self.data_loaded or self.raw_data is None or not self.data_keys:
            return
        
        # 获取数据字典
        attention_scores_dict = self.raw_data.get('attention_scores_dict', self.raw_data)
        
        # 按需加载数据
        for i, key in enumerate(self.data_keys):
            info = attention_scores_dict[key]
            if isinstance(info, dict):
                self.voc_names[i] = info.get('voc_name', 'unknown')
                self.or_names[i] = info.get('or_name', 'unknown')
                self.attention_matrices[i] = info.get('attention_matrix', [])
        
        self.data_loaded = True
        
        # 释放不需要的原始数据引用，节省内存
        if self.raw_attention_weights is None:
            del self.raw_data
            self.raw_data = None
            
    def load_data(self):
        """兼容旧版API的完整数据加载方法"""
        self._lazy_load_data()
    
    def get_sample_by_index(self, index):
        """通过索引获取样本"""
        # 确保数据已加载
        self._lazy_load_data()
        
        if index < 0 or index >= len(self.voc_names):
            raise IndexError(f"样本索引超出范围 [0, {len(self.voc_names)-1}]")
        
        # 只返回需要的数据，不保留整个样本在内存
        return {
            'voc_name': self.voc_names[index],
            'or_name': self.or_names[index],
            'attention_matrix': self.attention_matrices[index]
        }
    
    def plot_attention_heatmap(self, index=None, figsize=(12, 10), 
                              cmap='viridis', show_colorbar=True, save_path=None):
        """绘制注意力热图"""
        # 获取要可视化的样本
        sample = self.get_sample_by_index(index)
        
        # 创建热图
        plt.figure(figsize=figsize)
        
        # 获取注意力矩阵并确保转换为浮点型
        attention_matrix = np.array(sample['attention_matrix'], dtype=np.float32)
        
        # 转置矩阵，使横轴为蛋白质，纵轴为小分子
        attention_matrix = attention_matrix.T
        
        # 绘制热图
        sns.heatmap(attention_matrix, cmap=cmap, square=False, 
                   cbar=show_colorbar, xticklabels=False, yticklabels=False)
        
        # 设置标题
        plt.title(f"Attention Heatmap: {sample['voc_name']} vs {sample['or_name']}", fontsize=16)
        
        # 设置坐标轴标签
        plt.xlabel("Protein", fontsize=14)
        plt.ylabel("Ligand", fontsize=14)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图片
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt.gcf(), sample
    
    def _load_or_masks(self, feature_file_path):
        """从特征文件加载OR掩码，基于特征向量是否全为0来确定掩码"""
        import pickle
        import h5py  # 动态导入HDF5支持库
        try:  # 加载特征文件 - 支持HDF5格式文件
            if feature_file_path.endswith('.h5') or feature_file_path.endswith('.hdf5'):
                with h5py.File(feature_file_path, 'r') as f:
                    or_features = []
                    or_names = []
                    for key in f.keys():
                        or_features.append(np.array(f[key]))
                        or_names.append(str(key))
                    feature_data = (or_features, or_names)
            else:
                with open(feature_file_path, 'rb') as f:
                    feature_data = pickle.load(f)
                
            # 检查feature_data的格式并提取OR特征和名称
            if isinstance(feature_data, dict):
                if 'or_features' in feature_data:
                    or_features = feature_data['or_features']
                    or_names = feature_data.get('or_names', [])
                elif 'features' in feature_data and 'names' in feature_data:
                    or_features = feature_data['features']
                    or_names = feature_data['names']
                else:
                    or_features = list(feature_data.values())
                    or_names = list(feature_data.keys())
            elif isinstance(feature_data, tuple) and len(feature_data) == 2:
                or_features, or_names = feature_data
            else:
                raise ValueError(f"不支持的特征文件格式: {type(feature_data)}")
            
            # 确保OR特征是numpy数组
            if not isinstance(or_features, np.ndarray):
                or_features = np.array(or_features)
            
            # 为每个OR计算掩码（完全照搬predict.py中的逻辑）
            for i, or_name in enumerate(or_names):
                if i < len(or_features):
                    or_feature = or_features[i]
                    # 创建OR掩码：判断每个特征向量是否全为0
                    # 与predict.py中的掩码生成逻辑保持完全一致
                    mask = np.array([not np.all(vec == 0) for vec in or_feature])
                    
                    # 存储掩码
                    self.or_masks[or_name] = mask
        except Exception as e:
            print(f"警告：无法加载OR特征文件 {feature_file_path}: {e}")
            
    def compute_or_attention_sums(self, save_path=None, batch_size=100):
        """将400*200的交叉注意力分数矩阵压缩为400*1并保存到CSV文件
        
        Args:
            save_path: 结果保存路径
            batch_size: 批处理大小，用于内存优化
        """
        # 创建一个字典来存储每个OR的注意力分数求和结果
        or_attention_sums = {}
        
        # 确保数据已加载
        self._lazy_load_data()
        
        # 检查是否有PyTorch库可用
        has_torch = False
        try:
            import torch
            has_torch = True
        except ImportError:
            pass
        
        # 分批处理样本
        total_samples = len(self.or_names)
        for batch_start in range(0, total_samples, batch_size):
            batch_end = min(batch_start + batch_size, total_samples)
            
            # 处理当前批次
            for i in range(batch_start, batch_end):
                or_name = self.or_names[i]
                
                try:
                    # 尝试获取注意力矩阵
                    attention_matrix = None
                    
                    # 优先使用原始注意力权重
                    if self.raw_attention_weights is not None:
                        try:
                            # 处理不同类型的raw_attention_weights
                            if isinstance(self.raw_attention_weights, dict):
                                # 如果是字典，尝试获取'protein_cross'键的值
                                if 'protein_cross' in self.raw_attention_weights:
                                    tensor_data = self.raw_attention_weights['protein_cross']
                                    # 如果是列表，获取第i个元素
                                    if isinstance(tensor_data, list) and i < len(tensor_data):
                                        tensor_data = tensor_data[i]
                            else:
                                # 尝试直接通过索引访问
                                tensor_data = self.raw_attention_weights[i]
                            
                            # 处理PyTorch张量
                            if has_torch and isinstance(tensor_data, torch.Tensor):
                                # 如果是CUDA张量，先转移到CPU
                                if tensor_data.is_cuda:
                                    attention_matrix = tensor_data.cpu().detach().numpy().astype(np.float32)
                                else:
                                    attention_matrix = tensor_data.detach().numpy().astype(np.float32)
                                # 释放张量内存
                                del tensor_data
                            else:
                                attention_matrix = np.array(tensor_data, dtype=np.float32)
                                # 释放数组内存
                                del tensor_data
                        except:
                            # 如果无法获取原始权重，回退到使用现有矩阵
                            attention_matrix = np.array(self.attention_matrices[i], dtype=np.float32)
                    else:
                        # 如果没有原始权重，则使用现有的矩阵
                        attention_matrix = np.array(self.attention_matrices[i], dtype=np.float32)
                    
                    # 确保矩阵是有效的
                    if attention_matrix is None or len(attention_matrix.shape) != 2:
                        attention_matrix = np.array([], dtype=np.float32)
                    
                    # 对每一位上的注意力分数求最大值（axis=1 表示对行求最大值，得到400*1的矩阵）
                    if len(attention_matrix.shape) == 2 and attention_matrix.shape[0] > 0:
                        # 计算所有位置的注意力最大值
                        attention_sums = np.max(attention_matrix, axis=1)
                        
                        # 使用OR掩码处理注意力分数
                        if or_name in self.or_masks:
                            mask = self.or_masks[or_name]
                            # 确保掩码与注意力分数长度匹配
                            if len(mask) <= len(attention_sums):
                                # 创建一个新的全零数组
                                masked_sums = np.zeros_like(attention_sums)
                                # 只将掩码为True的位置设置为原始注意力分数值
                                masked_sums[:len(mask)] = np.where(mask, attention_sums[:len(mask)], 0.0)
                                attention_sums = masked_sums
                        # 不再使用基于CSV文件的序列长度信息
                    else:
                        attention_sums = np.array([], dtype=np.float32)
                    
                    # 释放注意力矩阵内存
                    del attention_matrix
                    
                    # 将结果添加到字典中
                    or_attention_sums[or_name] = attention_sums
                except:
                    # 添加空结果，确保所有OR都有对应的条目
                    or_attention_sums[or_name] = np.array([], dtype=np.float32)
            
            # 打印进度信息
            print(f"进度: 已处理 {min(batch_end, total_samples)}/{total_samples} 样本")
        
        # 保存到CSV文件
        if save_path:
            # 确保目录存在
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            
            # 找出最长的OR序列长度
            max_length = 0
            if or_attention_sums:
                max_length = max(len(sums) for sums in or_attention_sums.values())
            
            # 创建CSV文件并写入数据
            with open(save_path, 'w', newline='', encoding='utf-8') as csvfile:
                csv_writer = csv.writer(csvfile)
                
                # 写入表头
                header = ['OR_name'] + [f'position_{i+1}' for i in range(max_length)]
                csv_writer.writerow(header)
                
                # 写入每个OR的数据（再次分批以减少内存使用）
                or_names_list = list(or_attention_sums.keys())
                for batch_start in range(0, len(or_names_list), batch_size):
                    batch_end = min(batch_start + batch_size, len(or_names_list))
                    
                    for j in range(batch_start, batch_end):
                        or_name = or_names_list[j]
                        sums = or_attention_sums[or_name]
                        
                        # 确保sums是numpy数组
                        if not isinstance(sums, np.ndarray):
                            sums = np.array(sums, dtype=np.float32)
                        
                        # 确保长度一致，不足的地方用0填充
                        if len(sums) > 0:
                            padded_sums = np.pad(sums, (0, max_length - len(sums)), 'constant', constant_values=0)
                        else:
                            padded_sums = np.zeros(max_length, dtype=np.float32)
                        
                        # 构建一行数据并写入
                        row = [or_name] + padded_sums.tolist()
                        csv_writer.writerow(row)
            
            print(f"OR注意力分数求和结果已保存到 {save_path}")
        
        # 释放部分内存
        if self.data_loaded:
            del self.attention_matrices
            self.attention_matrices = None
            self.data_loaded = False
            self._initialize_data_structure()
        
        return or_attention_sums


    # 解析命令行参数
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Attention Score Analysis Tool')
    parser.add_argument('--attention_file', type=str, default='attention_weights/attention_scores.pkl', 
                      help='注意力分数文件路径')
    parser.add_argument('--feature_file', type=str, default=None, 
                      help='OR特征文件路径，用于获取特征向量掩码')
    parser.add_argument('--sample_index', type=int, default=0, 
                      help='要分析的样本索引')
    parser.add_argument('--save_heatmap', type=str, default=None, 
                      help='热图保存路径')
    parser.add_argument('--save_or_sums', type=str, default=None, 
                      help='OR注意力分数求和结果保存路径')
    parser.add_argument('--max_samples', type=int, default=None, 
                      help='最大加载的样本数量（用于内存优化）')
    parser.add_argument('--batch_size', type=int, default=100, 
                      help='批处理大小（用于内存优化）')
    parser.add_argument('--low_memory', action='store_true', 
                      help='启用低内存模式')
    return parser

def run(args, command=None):
    
    # 创建分析器实例
    analyzer = AttentionAnalyzer(args.attention_file, max_samples=args.max_samples, feature_file_path=args.feature_file)
    
    # 绘制指定索引样本的注意力热图
    if args.save_heatmap:
        fig, sample = analyzer.plot_attention_heatmap(
            index=args.sample_index, 
            save_path=args.save_heatmap,
            cmap='coolwarm'
        )
    
    # 计算每个OR的注意力分数求和并保存
    if args.save_or_sums:
        batch_size = args.batch_size if args.low_memory else 1000  # 低内存模式下使用更小的批次
        or_attention_sums = analyzer.compute_or_attention_sums(
            save_path=args.save_or_sums, 
            batch_size=batch_size
        )
    
    # 显示热图（如果有绘制）
    if args.save_heatmap:
        plt.show()
        # 显示后释放图像资源
        plt.close('all')
    
    # 释放所有内存
    del analyzer

    # ---- manifest ---------------------------------------------------------
    out_dir = None
    if args.save_heatmap:
        out_dir = os.path.dirname(args.save_heatmap) or "."
    elif args.save_or_sums:
        out_dir = os.path.dirname(args.save_or_sums) or "."
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        files = []
        if args.save_heatmap:
            files.append(os.path.basename(args.save_heatmap))
        if args.save_or_sums:
            files.append(os.path.basename(args.save_or_sums))
        manifest = build_manifest(
            "attention_analyzer",
            probe="attention_analyzer",
            config={
                "sample_index": int(args.sample_index),
                "max_samples": args.max_samples,
                "batch_size": int(args.batch_size),
                "low_memory": bool(args.low_memory),
            },
            inputs={
                "attention_file": str(args.attention_file),
                "feature_file": str(args.feature_file) if args.feature_file else None,
            },
            extra={"files": files},
            command=command,
        )
        write_manifest(out_dir, manifest)


if __name__ == '__main__':
    main()

def main(argv=None) -> int:
    import sys
    args = build_parser().parse_args(argv)
    run(args, command=" ".join(sys.argv))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
