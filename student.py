"""
Student 모델 모듈 (DistillVLM)
- Teacher(OSCAR, 12레이어)로부터 지식을 전달받는 경량 모델
- 논문에서는 6레이어 또는 4레이어 구성 사용
- Teacher와 동일한 입력 형식을 사용하되, 레이어 수를 줄여 경량화
- Hidden size는 Teacher와 동일 (768)하게 유지하여 직접 비교 가능
"""

import torch
import torch.nn as nn
from transformers import BertModel, BertConfig
from teacher import VisualEmbedding


class DistillVLM(nn.Module):
    """
    DistillVLM Student 모델
    - OSCAR의 경량 버전으로, 레이어 수를 줄임 (12 → 6 또는 4)
    - Teacher로부터 Attention, Hidden State, Prediction 지식을 전달받음
    - 레이어 매핑: Student의 각 레이어가 Teacher의 특정 레이어에 대응
      예) 6-layer Student → Teacher 레이어 {2, 4, 6, 8, 10, 12}에 매핑
    """

    def __init__(self, config=None, num_hidden_layers=6, visual_feat_dim=2048,
                 num_labels=None, task="captioning"):
        """
        Args:
            config: BertConfig 객체 (None이면 기본값으로 생성)
            num_hidden_layers: Student 모델의 Transformer 레이어 수 (기본 6)
            visual_feat_dim: 시각적 특징 차원
            num_labels: 분류 태스크의 레이블 수 (VQA용)
            task: 태스크 유형 ("captioning" 또는 "vqa")
        """
        super().__init__()

        if config is None:
            config = BertConfig.from_pretrained("bert-base-uncased")

        # Student 모델 설정: 레이어 수 변경
        config.num_hidden_layers = num_hidden_layers
        config.output_attentions = True
        config.output_hidden_states = True

        self.config = config
        self.task = task
        self.num_labels = num_labels
        self.num_hidden_layers = num_hidden_layers

        # BERT 백본 (Student는 축소된 레이어 수)
        self.bert = BertModel(config=config)

        # Teacher의 임베딩 가중치로 초기화 (선택적)
        self._init_from_pretrained()

        # 시각적 임베딩 모듈 (Teacher와 동일 구조)
        self.visual_embedding = VisualEmbedding(
            visual_feat_dim=visual_feat_dim,
            hidden_size=config.hidden_size,
            dropout=config.hidden_dropout_prob,
        )

        # Hidden state 투영 레이어 (Teacher-Student 차원이 다를 경우 사용)
        # 논문에서는 같은 hidden_size를 사용하므로 identity로 설정
        self.hidden_projection = nn.Linear(config.hidden_size, config.hidden_size)

        # 태스크별 출력 헤드
        if task == "captioning":
            self.cls_head = nn.Sequential(
                nn.Linear(config.hidden_size, config.hidden_size),
                nn.GELU(),
                nn.LayerNorm(config.hidden_size),
                nn.Linear(config.hidden_size, config.vocab_size),
            )
        elif task == "vqa":
            assert num_labels is not None, "VQA 태스크에는 num_labels가 필요합니다"
            self.cls_head = nn.Sequential(
                nn.Linear(config.hidden_size, config.hidden_size * 2),
                nn.GELU(),
                nn.LayerNorm(config.hidden_size * 2),
                nn.Linear(config.hidden_size * 2, num_labels),
            )

    def _init_from_pretrained(self):
        """
        bert-base-uncased의 가중치에서 Student 모델 초기화
        Teacher의 하위 레이어 가중치를 Student에 복사하여 학습 안정화
        논문에서는 Teacher의 짝수 레이어를 선택하여 초기화
        """
        try:
            pretrained = BertModel.from_pretrained("bert-base-uncased")

            # 임베딩 레이어 복사
            self.bert.embeddings.load_state_dict(pretrained.embeddings.state_dict())

            # Teacher 레이어에서 균등 간격으로 선택하여 Student 레이어 초기화
            teacher_num_layers = 12
            student_num_layers = self.num_hidden_layers
            # 매핑: Student 레이어 i → Teacher 레이어 (i+1) * teacher_num / student_num - 1
            layer_mapping = self.get_layer_mapping(teacher_num_layers)

            for student_idx, teacher_idx in enumerate(layer_mapping):
                if teacher_idx < teacher_num_layers:
                    self.bert.encoder.layer[student_idx].load_state_dict(
                        pretrained.encoder.layer[teacher_idx].state_dict()
                    )

            # Pooler 복사
            self.bert.pooler.load_state_dict(pretrained.pooler.state_dict())

            del pretrained
            print(f"[Student] bert-base-uncased에서 {student_num_layers}개 레이어 초기화 완료")
            print(f"[Student] 레이어 매핑 (Student → Teacher): {list(enumerate(layer_mapping))}")
        except Exception as e:
            print(f"[Student] 사전학습 가중치 초기화 실패 (무작위 초기화 사용): {e}")

    def get_layer_mapping(self, teacher_num_layers=12):
        """
        Student-Teacher 레이어 매핑 계산
        논문에서는 균등 간격 매핑을 사용:
          6-layer Student → Teacher {1, 3, 5, 7, 9, 11} (0-indexed)
          4-layer Student → Teacher {2, 5, 8, 11} (0-indexed)

        Returns:
            list: Student 레이어에 대응하는 Teacher 레이어 인덱스 리스트
        """
        interval = teacher_num_layers // self.num_hidden_layers
        mapping = []
        for i in range(self.num_hidden_layers):
            teacher_idx = (i + 1) * interval - 1
            mapping.append(teacher_idx)
        return mapping

    def forward(self, input_ids, attention_mask=None, token_type_ids=None,
                visual_feats=None, visual_attention_mask=None, labels=None):
        """
        Student 모델의 순전파

        Args:
            input_ids: [batch_size, seq_len] 텍스트 토큰 ID
            attention_mask: [batch_size, seq_len] 어텐션 마스크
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

            if attention_mask is None:
                attention_mask = torch.ones(batch_size, seq_len, device=input_ids.device)
            if visual_attention_mask is None:
                visual_attention_mask = torch.ones(batch_size, num_regions, device=input_ids.device)
            combined_attention_mask = torch.cat([attention_mask, visual_attention_mask], dim=1)
        else:
            combined_embeddings = text_embeddings
            combined_attention_mask = attention_mask

        # BERT 인코더 실행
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

        sequence_output = encoder_outputs.last_hidden_state
        text_output = sequence_output[:, :seq_len, :]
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
                loss_fn = nn.BCEWithLogitsLoss()
                loss = loss_fn(logits, labels)

        # Hidden state 투영 (KD에서 Teacher와 비교 시 사용)
        projected_hidden_states = []
        for hidden_state in encoder_outputs.hidden_states:
            projected_hidden_states.append(self.hidden_projection(hidden_state))

        return {
            "loss": loss,
            "logits": logits,
            "hidden_states": encoder_outputs.hidden_states,           # 원본 hidden states
            "projected_hidden_states": tuple(projected_hidden_states), # 투영된 hidden states (KD용)
            "attentions": encoder_outputs.attentions,                  # 어텐션 맵
            "pooled_output": pooled_output,
            "sequence_output": sequence_output,
        }

    def get_num_layers(self):
        """모델의 Transformer 레이어 수 반환"""
        return self.num_hidden_layers


def create_student(num_hidden_layers=6, task="captioning", num_labels=None,
                   visual_feat_dim=2048, pretrained_path=None):
    """
    DistillVLM Student 모델 생성 유틸리티 함수

    Args:
        num_hidden_layers: Student 레이어 수 (논문: 6 또는 4)
        task: 태스크 유형
        num_labels: VQA 정답 수
        visual_feat_dim: 시각적 특징 차원
        pretrained_path: 사전학습 가중치 경로
    Returns:
        DistillVLM: 생성된 Student 모델
    """
    model = DistillVLM(
        num_hidden_layers=num_hidden_layers,
        visual_feat_dim=visual_feat_dim,
        num_labels=num_labels,
        task=task,
    )

    if pretrained_path is not None:
        state_dict = torch.load(pretrained_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[Student] 누락된 가중치: {missing[:5]}...")
        if unexpected:
            print(f"[Student] 예상치 못한 가중치: {unexpected[:5]}...")
        print(f"[Student] 사전학습 가중치 로드 완료: {pretrained_path}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Student] 레이어 수: {num_hidden_layers}")
    print(f"[Student] 전체 파라미터: {total_params:,} / 학습 가능: {trainable_params:,}")

    return model
