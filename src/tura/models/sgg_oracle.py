from __future__ import annotations

import copy
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as torch_f
import torchvision
from huggingface_hub import snapshot_download
from torchvision.models.resnet import ResNet101_Weights, resnet101
from torchvision.ops.misc import FrozenBatchNorm2d


COCO_INSTANCE_CATEGORY_NAMES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A", "N/A",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table",
    "N/A", "N/A", "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "N/A", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

VG_STATS_URL = "https://raw.githubusercontent.com/Scarecrow0/SGTR/main/data/datasets/VG_statistics.json"


def build_coco_to_vg_mapping(vg_label_to_idx: dict[str, int], num_vg_classes: int) -> dict[int, int]:
    manual_map = {
        "person": "person", "bicycle": "bike", "car": "car", "motorcycle": "motorcycle",
        "airplane": "airplane", "bus": "bus", "train": "train", "truck": "truck",
        "boat": "boat", "traffic light": "light", "fire hydrant": "hydrant",
        "stop sign": "sign", "parking meter": "meter", "bench": "bench",
        "bird": "bird", "cat": "cat", "dog": "dog", "horse": "horse",
        "sheep": "sheep", "cow": "cow", "elephant": "elephant", "bear": "bear",
        "zebra": "zebra", "giraffe": "giraffe", "backpack": "bag", "umbrella": "umbrella",
        "handbag": "bag", "tie": "tie", "suitcase": "bag", "frisbee": "frisbee",
        "skis": "ski", "snowboard": "snowboard", "sports ball": "ball", "kite": "kite",
        "baseball bat": "bat", "baseball glove": "glove", "skateboard": "skateboard",
        "surfboard": "surfboard", "tennis racket": "racket", "bottle": "bottle",
        "wine glass": "glass", "cup": "cup", "fork": "fork", "knife": "knife",
        "spoon": "spoon", "bowl": "bowl", "banana": "banana", "apple": "apple",
        "sandwich": "sandwich", "orange": "orange", "broccoli": "vegetable",
        "carrot": "vegetable", "hot dog": "food", "pizza": "pizza", "donut": "donut",
        "cake": "cake", "chair": "chair", "couch": "seat", "potted plant": "plant",
        "bed": "bed", "dining table": "table", "toilet": "toilet", "tv": "screen",
        "laptop": "laptop", "mouse": "mouse", "remote": "remote", "keyboard": "keyboard",
        "cell phone": "phone", "microwave": "microwave", "oven": "oven",
        "toaster": "toaster", "sink": "sink", "refrigerator": "refrigerator",
        "book": "book", "clock": "clock", "vase": "vase", "scissors": "scissors",
        "teddy bear": "bear", "hair drier": "dryer", "toothbrush": "toothbrush",
    }
    fallback_idx = vg_label_to_idx.get("object", 1)
    if fallback_idx >= num_vg_classes:
        fallback_idx = 0
    mapping: dict[int, int] = {}
    for idx, coco_name in enumerate(COCO_INSTANCE_CATEGORY_NAMES):
        vg_name = manual_map.get(coco_name, coco_name)
        mapped = vg_label_to_idx.get(vg_name, fallback_idx)
        mapping[idx] = mapped if mapped < num_vg_classes else fallback_idx
    return mapping


def _get_clones(module: nn.Module, n_layers: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n_layers)])


def _get_activation_fn(activation: str):
    if activation == "relu":
        return torch_f.relu
    if activation == "gelu":
        return torch_f.gelu
    if activation == "glu":
        return torch_f.glu
    raise RuntimeError(f"Unsupported activation: {activation}")


class Transformer(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        normalize_before: bool = False,
    ):
        super().__init__()
        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation, normalize_before)
        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, activation, normalize_before)
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, nn.LayerNorm(d_model) if normalize_before else None)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, nn.LayerNorm(d_model))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(self, src, mask, query_embed, pos_embed):
        batch, channels, height, width = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        pos_embed = pos_embed.flatten(1).permute(1, 0).unsqueeze(1).repeat(1, batch, 1)
        query_embed = query_embed.permute(1, 0, 2)
        if mask is not None:
            mask = mask.flatten(1)
        memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed)
        target = torch.zeros_like(query_embed)
        hidden = self.decoder(target, memory, memory_key_padding_mask=mask, pos=pos_embed, query_pos=query_embed)
        return hidden.transpose(1, 2), memory.permute(1, 2, 0).view(batch, channels, height, width)


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer: nn.Module, num_layers: int, norm: nn.Module | None = None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.norm = norm

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask, pos=pos)
        if self.norm is not None:
            output = self.norm(output)
        return output


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer: nn.Module, num_layers: int, norm: nn.Module | None = None):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.norm = norm

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None, pos=None, query_pos=None):
        output = tgt
        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask, memory_mask=memory_mask, tgt_key_padding_mask=tgt_key_padding_mask, memory_key_padding_mask=memory_key_padding_mask, pos=pos, query_pos=query_pos)
        if self.norm is not None:
            output = self.norm(output)
        return output.unsqueeze(0)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        query = key = self.with_pos_embed(src, pos)
        src2 = self.self_attn(query, key, value=src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        return self.norm2(src + self.dropout2(src2))

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None, pos=None, query_pos=None):
        query = key = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(query, key, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        tgt = self.norm1(tgt + self.dropout1(tgt2))
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout3(tgt2))


class Joiner(nn.Sequential):
    def forward(self, tensor_list):
        features = self[0](tensor_list)
        outputs = []
        positions = []
        for _, feature in features.items():
            outputs.append(feature)
            positions.append(self[1](feature).to(feature.dtype))
        return outputs, positions


class PositionEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale or (2 * np.pi)

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.zeros(x.shape[-2:], dtype=torch.bool, device=x.device)
        not_mask = ~mask
        y_embed = not_mask.cumsum(0, dtype=torch.float32)
        x_embed = not_mask.cumsum(1, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[-1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, -1:] + eps) * self.scale
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        return torch.cat((pos_y, pos_x), dim=2).permute(2, 0, 1)


class Backbone(nn.Module):
    def __init__(self, dilation: bool = False):
        super().__init__()
        backbone = resnet101(
            weights=ResNet101_Weights.IMAGENET1K_V1,
            replace_stride_with_dilation=[False, False, dilation],
            norm_layer=FrozenBatchNorm2d,
        )
        self.body = nn.Sequential(*list(backbone.children())[:-2])
        self.num_channels = 2048

    def forward(self, tensor_list):
        return {"0": self.body(tensor_list)}


class SGTR(nn.Module):
    def __init__(self, hidden_dim: int, num_entities: int, num_predicates: int):
        super().__init__()
        backbone = Backbone(dilation=False)
        position_embedding = PositionEmbeddingSine(128, normalize=True)
        self.backbone = Joiner(backbone, position_embedding)
        self.transformer = Transformer(d_model=hidden_dim, nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048)
        self.entity_embed = nn.Embedding(num_entities, hidden_dim)
        self.entity_classifier = nn.Linear(hidden_dim, num_entities)
        self.predicate_classifier = nn.Linear(hidden_dim, num_predicates)
        self.input_proj = nn.Conv2d(self.backbone[0].num_channels, hidden_dim, kernel_size=1)
        self.num_entities = num_entities

    def forward(self, samples, entities, boxes):
        del boxes
        entities = torch.clamp(entities, 0, self.num_entities - 1)
        features, pos = self.backbone(samples)
        src = features[-1]
        hidden, _ = self.transformer(self.input_proj(src), None, self.entity_embed(entities), pos[-1])
        return {
            "pred_logits": self.entity_classifier(hidden)[-1],
            "pred_rel_logits": self.predicate_classifier(hidden)[-1],
        }


@dataclass(slots=True)
class RelationCandidate:
    subject_idx: int
    object_idx: int
    subj_name: str
    obj_name: str
    predicate: str
    confidence: float


def download_sgtr_assets(
    root: str | Path,
    checkpoint_url: str | None = None,
    repo_id: str | None = None,
    checkpoint_filename: str = "sgtr_vg_new.pth",
) -> Path:
    root_path = Path(root).expanduser().resolve()
    root_path.mkdir(parents=True, exist_ok=True)
    vocab_path = root_path / "VG_statistics.json"
    if not vocab_path.exists():
        urlretrieve(VG_STATS_URL, vocab_path)
    if repo_id:
        snapshot_download(repo_id=repo_id, local_dir=str(root_path), local_dir_use_symlinks=False)
    elif checkpoint_url:
        checkpoint_path = root_path / checkpoint_filename
        if not checkpoint_path.exists():
            urlretrieve(checkpoint_url, checkpoint_path)
    return root_path


class SceneGraphOracle:
    def __init__(
        self,
        device: torch.device,
        model_root: str | Path,
        checkpoint_name: str = "sgtr_vg_new.pth",
    ):
        self.device = device
        self.model_root = Path(model_root).expanduser().resolve()
        stats_path, checkpoint_path = self._resolve_asset_paths(self.model_root, checkpoint_name)
        if not stats_path.exists():
            raise FileNotFoundError(f"Missing VG statistics file: {stats_path}")
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing SGTR checkpoint: {checkpoint_path}")
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.vocab = {"objects": stats["idx_to_label"], "predicates": stats["idx_to_predicate"]}
        self.label_to_idx = stats["label_to_idx"]
        self.num_vg_classes = len(self.vocab["objects"])
        self.coco_to_vg = build_coco_to_vg_mapping(self.label_to_idx, self.num_vg_classes)
        self.model = SGTR(hidden_dim=256, num_entities=self.num_vg_classes, num_predicates=len(self.vocab["predicates"]))
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        self.model.load_state_dict(state_dict, strict=False)
        self.model.to(device).eval()
        self.norm_transform = torchvision.transforms.Compose(
            [torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )

    @staticmethod
    def _resolve_asset_paths(model_root: Path, checkpoint_name: str) -> tuple[Path, Path]:
        direct_stats = model_root / "VG_statistics.json"
        direct_ckpt = model_root / checkpoint_name
        nested_stats = model_root / "SGG" / "VG_statistics.json"
        nested_ckpt = model_root / "SGG" / checkpoint_name
        if direct_stats.exists() or direct_ckpt.exists():
            return direct_stats, direct_ckpt
        return nested_stats, nested_ckpt

    def convert_labels_coco_to_vg(self, coco_labels: torch.Tensor) -> torch.Tensor:
        vg_labels = [self.coco_to_vg.get(label.item(), 1) for label in coco_labels]
        return torch.clamp(torch.tensor(vg_labels, device=self.device), 0, self.num_vg_classes - 1)

    @staticmethod
    def pair_index(subject_idx: int, object_idx: int, num_entities: int) -> int:
        return subject_idx * (num_entities - 1) + (object_idx if object_idx < subject_idx else object_idx - 1)

    def get_relation_logits(self, image_tensor: torch.Tensor, coco_labels: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        vg_labels = self.convert_labels_coco_to_vg(coco_labels)
        processed = self.norm_transform(image_tensor)
        outputs = self.model(processed, vg_labels.unsqueeze(0), boxes.unsqueeze(0))
        return outputs["pred_rel_logits"][0]

    def get_scene_graph(self, prediction, image_tensor: torch.Tensor, top_n: int = 15, temperature: float = 0.2) -> dict[str, object]:
        if len(prediction.labels) < 2:
            return {"boxes": prediction.boxes, "labels": prediction.labels, "relations": []}
        relation_logits = self.get_relation_logits(image_tensor, prediction.labels, prediction.boxes)
        relation_probs = (relation_logits / temperature).softmax(-1)
        candidates: list[RelationCandidate] = []
        for subject_idx, object_idx in itertools.permutations(range(len(prediction.labels)), 2):
            rel_idx = self.pair_index(subject_idx, object_idx, len(prediction.labels))
            if rel_idx >= relation_probs.shape[0]:
                continue
            confidence, predicate_idx = relation_probs[rel_idx].topk(1)
            if predicate_idx.item() <= 0:
                continue
            candidates.append(
                RelationCandidate(
                    subject_idx=subject_idx,
                    object_idx=object_idx,
                    subj_name=COCO_INSTANCE_CATEGORY_NAMES[prediction.labels[subject_idx].item()],
                    obj_name=COCO_INSTANCE_CATEGORY_NAMES[prediction.labels[object_idx].item()],
                    predicate=self.vocab["predicates"].get(str(predicate_idx.item()), "unknown"),
                    confidence=float(confidence.item()),
                )
            )
        candidates.sort(key=lambda item: item.confidence, reverse=True)
        return {
            "boxes": prediction.boxes,
            "labels": prediction.labels,
            "relations": [asdict(item) for item in candidates[:top_n]],
        }

    def compare_relations(self, clean_relations: list[dict], adv_relations: list[dict]) -> dict[str, object]:
        clean_pairs = {(item["subject_idx"], item["object_idx"]): item["predicate"] for item in clean_relations}
        adv_pairs = {(item["subject_idx"], item["object_idx"]): item["predicate"] for item in adv_relations}
        changed = [pair for pair, predicate in clean_pairs.items() if adv_pairs.get(pair) != predicate]
        added = [pair for pair in adv_pairs if pair not in clean_pairs]
        removed = [pair for pair in clean_pairs if pair not in adv_pairs]
        return {"changed_pairs": changed, "added_pairs": added, "removed_pairs": removed}
