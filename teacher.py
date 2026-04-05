"""
Teacher 모델 모듈 (OSCAR)
- OSCAR: Object-Semantics Aligned Pre-training for Vision-Language Tasks
- BERT 기반 아키텍처에 시각적 특징을 결합한 멀티모달 모델
- 객체 태그를 앵커 포인트로 사용하여 텍스트-이미지 정렬
- 12-layer Transformer (BERT-base 크기)
"""

import torch
import torch.nn as nn
from transformers import BertModel, BertConfig, BertPreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions


class VisualEmbedding(nn.Module):
    """
    시각적 특징을 BERT 임베딩 공간으로 변환하는 모듈
    Bottom-Up Attention으로 추출된 영역 특징(2048차원)을
    BERT hidden size(768차원)로 투영
    """

    def __init__(self, visual_feat_dim=2048, hidden_size=768, dropout=0.1):
        super().__init__()
        self.visual_feat_dim = visual_feat_dim
        self.hidden_size = hidden_size

        # 시각적 특징 투영 레이어
        self.visual_projection = nn.Sequential(
            nn.Linear(visual_feat_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
        )

        # 위치 인코딩 (바운딩 박스 좌표 기반)
        self.box_projection = nn.Sequential(
            nn.Linear(4, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, visual_feats, boxes=None):
        """
        Args:
            visual_feats: [batch_size, num_regions, visual_feat_dim]
            boxes: [batch_size, num_regions, 4] (바운딩 박스 좌표)
        Returns:
            visual_embeddings: [batch_size, num_regions, hidden_size]
        """
        visual_embeddings = self.visual_projection(visual_feats)

        if boxes is not None:
            box_embeddings = self.box_projection(boxes)
            visual_embeddings = visual_embeddings + box_embeddings

        return visual_embeddings


class OscarModel(nn.Module):
    """
    OSCAR Teacher 모델
    - BERT-base (12 레이어, 768 hidden, 12 attention heads)를 백본으로 사용
    - 시각적 특징과 텍스트 토큰을 결합하여 멀티모달 표현 학습
    - 객체 태그를 텍스트로 변환하여 입력에 포함 (앵커 포인트 역할)

    입력 형식: [CLS] text_tokens [SEP] object_tags [SEP] + visual_features
    """

    def __init__(self, config=None, visual_feat_dim=2048, num_labels=None, task="captioning"):
        """
        Args:
            config: BertConfig 객체 (None이면 기본값 사용)
            visual_feat_dim: 시각적 특징 차원 (기본 2048)
            num_labels: 분류 태스크의 레이블 수 (VQA용)
            task: 태스크 유형 ("captioning" 또는 "vqa")
        """
        super().__init__()

        if config is None:
            config = BertConfig.from_pretrained("bert-base-uncased")

        # output_attentions, output_hidden_states 활성화 (KD에 필요)
        config.output_attentions = True
        config.output_hidden_states = True

        self.config = config
        self.task = task
        self.num_labels = num_labels

        # BERT 백본 (Teacher는 12 레이어)
        self.bert = BertModel.from_pretrained("bert-base-uncased", config=config)

        # 시각적 임베딩 모듈
        self.visual_embedding = VisualEmbedding(
            visual_feat_dim=visual_feat_dim,
            hidden_size=config.hidden_size,
            dropout=config.hidden_dropout_prob,
        )

        # 태스크별 출력 헤드
        if task == "captioning":
            # 캡셔닝: MLM 헤드 (단어 예측)
            self.cls_head = nn.Sequential(
                nn.Linear(config.hidden_size, config.hidden_size),
                nn.GELU(),
                nn.LayerNorm(config.hidden_size),
                nn.Linear(config.hidden_size, config.vocab_size),
            )
        elif task == "vqa":
            # VQA: 분류 헤드
            assert num_labels is not None, "VQA 태스크에는 num_labels가 필요합니다"
            self.cls_head = nn.Sequential(
                nn.Linear(config.hidden_size, config.hidden_size * 2),
                nn.GELU(),
                nn.LayerNorm(config.hidden_size * 2),
                nn.Linear(config.hidden_size * 2, num_labels),
            )

    def forward(self, input_ids, attention_mask=None, token_type_ids=None,
                visual_feats=None, visual_attention_mask=None, labels=None):
        """
        Args:
            input_ids: [batch_size, seq_len] 텍스트 토큰 ID
            attention_mask: [batch_size, seq_len] 텍스트 어텐션 마스크
            token_type_ids: [batch_size, seq_len] 세그먼트 ID
            visual_feats: [batch_size, num_regions, visual_feat_dim] 시각적 특징
            visual_attention_mask: [batch_size, num_regions] 시각적 어텐션 마스크
            labels: 태스크별 레이블
        Returns:
            dict: 모델 출력 (loss, logits, hidden_states, attentions)
        """
        batch_size = input_ids.size(0)
        seq_len = input_ids.size(1)

        # 텍스트 임베딩
        text_embeddings = self.bert.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
        )

        # 시각적 임베딩
        if visual_feats is not None:
            visual_embeddings = self.visual_embedding(visual_feats)
            num_regions = visual_feats.size(1)

            # 텍스트와 시각적 임베딩 결합
            combined_embeddings = torch.cat([text_embeddings, visual_embeddings], dim=1)

            # 어텐션 마스크 결합
            if attention_mask is None:
                attention_mask = torch.ones(batch_size, seq_len, device=input_ids.device)
            if visual_attention_mask is None:
                visual_attention_mask = torch.ones(batch_size, num_regions, device=input_ids.device)
            combined_attention_mask = torch.cat([attention_mask, visual_attention_mask], dim=1)
        else:
            combined_embeddings = text_embeddings
            combined_attention_mask = attention_mask

        # BERT 인코더에 결합된 임베딩 전달
        # extended attention mask 생성
        extended_attention_mask = self.bert.get_extended_attention_mask(
            combined_attention_mask, combined_embeddings.shape[:2], combined_embeddings.device
        )

        encoder_outputs = self.bert.encoder(
            combined_embeddings,
            attention_mask=extended_attention_mask,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
        )

        # 시퀀스 출력
        sequence_output = encoder_outputs.last_hidden_state
        # 텍스트 부분만 추출 (로짓 계산용)
        text_output = sequence_output[:, :seq_len, :]

        # 풀링된 출력 ([CLS] 토큰)
        pooled_output = sequence_output[:, 0, :]

        # 태스크별 로짓 계산
        if self.task == "captioning":
            logits = self.cls_head(text_output)
        elif self.task == "vqa":
            logits = self.cls_head(pooled_output)
        else:
            logits = None

        # 손실 계산
        loss = None
        if labels is not None:
            if self.task == "captioning":
                loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
                loss = loss_fn(logits.view(-1, self.config.vocab_size), labels.view(-1))
            elif self.task == "vqa":
                # BCE 손실 (소프트 레이블)
                loss_fn = nn.BCEWithLogitsLoss()
                loss = loss_fn(logits, labels)

        return {
            "loss": loss,
            "logits": logits,
            "hidden_states": encoder_outputs.hidden_states,  # 튜플: (임베딩 출력, 레이어1, ..., 레이어12)
            "attentions": encoder_outputs.attentions,         # 튜플: (레이어1, ..., 레이어12)
            "pooled_output": pooled_output,
            "sequence_output": sequence_output,
        }

    def get_num_layers(self):
        """모델의 Transformer 레이어 수 반환"""
        return self.config.num_hidden_layers


def load_oscar_teacher(task="captioning", num_labels=None, pretrained_path=None,
                       visual_feat_dim=2048, quantize=False):
    """
    OSCAR Teacher 모델 로드 유틸리티 함수

    Args:
        task: 태스크 유형 ("captioning" 또는 "vqa")
        num_labels: VQA 정답 수
        pretrained_path: 사전학습 가중치 경로 (None이면 bert-base-uncased 초기화)
        visual_feat_dim: 시각적 특징 차원
        quantize: INT8 양자화 적용 여부 (VRAM 절약용)
    Returns:
        OscarModel: 로드된 Teacher 모델
    """
    config = BertConfig.from_pretrained("bert-base-uncased")
    config.output_attentions = True
    config.output_hidden_states = True

    model = OscarModel(
        config=config,
        visual_feat_dim=visual_feat_dim,
        num_labels=num_labels,
        task=task,
    )

    # 사전학습 가중치가 있으면 로드
    if pretrained_path is not None:
        state_dict = torch.load(pretrained_path, map_location="cpu")
        # 키 매칭이 안 되는 경우를 처리
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[Teacher] 누락된 가중치: {missing[:5]}...")
        if unexpected:
            print(f"[Teacher] 예상치 못한 가중치: {unexpected[:5]}...")
        print(f"[Teacher] 사전학습 가중치 로드 완료: {pretrained_path}")
    else:
        print("[Teacher] bert-base-uncased 가중치로 초기화됨 (OSCAR 사전학습 가중치 미사용)")

    # INT8 양자화 (VRAM 절약용, 요구사항 #5)
    if quantize:
        model = torch.quantization.quantize_dynamic(
            model, {nn.Linear}, dtype=torch.qint8
        )
        print("[Teacher] INT8 동적 양자화 적용 완료")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Teacher] 전체 파라미터: {total_params:,} / 학습 가능: {trainable_params:,}")

    return model
