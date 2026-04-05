"""
Knowledge Distillation 모듈
논문 "Compressing Visual-linguistic Model via Knowledge Distillation"의 핵심 구현

세 가지 증류 손실:
1. Attention Distillation: Teacher-Student 어텐션 맵 간 전이
2. Hidden State Distillation: Teacher-Student 히든 스테이트 간 전이
3. Prediction/Logit Distillation: Teacher-Student 출력 로짓 간 전이

두 가지 손실 함수 비교:
- MSE (Mean Squared Error): 직접적 거리 기반 손실
- NCE (Normalized Cross-Entropy): 정규화된 교차 엔트로피 기반 손실
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionDistillationLoss(nn.Module):
    """
    어텐션 전이 손실
    Teacher의 어텐션 맵을 Student가 모방하도록 학습
    논문 수식: L_attn = (1/h) * Σ_h MSE(A_s^h, A_t^h)
    여기서 h는 어텐션 헤드 수, A는 어텐션 맵

    MSE와 NCE 두 가지 방식을 지원:
    - MSE: 어텐션 맵 간 직접 거리 최소화
    - NCE: 어텐션 맵을 확률분포로 보고 교차 엔트로피 최소화
    """

    def __init__(self, loss_type="mse"):
        """
        Args:
            loss_type: 손실 함수 유형 ("mse" 또는 "nce")
        """
        super().__init__()
        self.loss_type = loss_type

    def forward(self, student_attentions, teacher_attentions, attention_mask=None):
        """
        Args:
            student_attentions: Student 어텐션 맵 리스트
                각 원소: [batch_size, num_heads, seq_len, seq_len]
            teacher_attentions: Teacher 어텐션 맵 리스트 (매핑된 레이어)
                각 원소: [batch_size, num_heads, seq_len, seq_len]
            attention_mask: [batch_size, seq_len] 어텐션 마스크 (패딩 무시용)
        Returns:
            loss: 어텐션 전이 손실 값
        """
        assert len(student_attentions) == len(teacher_attentions), \
            f"Student({len(student_attentions)})와 Teacher({len(teacher_attentions)}) 레이어 수 불일치"

        total_loss = 0.0
        num_layers = len(student_attentions)

        for student_attn, teacher_attn in zip(student_attentions, teacher_attentions):
            # Teacher 어텐션은 gradient 불필요
            teacher_attn = teacher_attn.detach()

            if self.loss_type == "mse":
                # MSE 손실: 어텐션 맵 간 직접 거리
                loss = F.mse_loss(student_attn, teacher_attn)
            elif self.loss_type == "nce":
                # NCE 손실: 정규화된 교차 엔트로피
                # 어텐션 맵을 확률분포로 정규화 후 KL divergence 계산
                # Student: log-softmax, Teacher: softmax (이미 확률분포)
                student_log_prob = F.log_softmax(student_attn, dim=-1)
                teacher_prob = F.softmax(teacher_attn, dim=-1)
                loss = F.kl_div(student_log_prob, teacher_prob, reduction="batchmean")
            else:
                raise ValueError(f"지원하지 않는 손실 유형: {self.loss_type}")

            total_loss += loss

        return total_loss / num_layers


class HiddenStateDistillationLoss(nn.Module):
    """
    히든 스테이트 전이 손실
    Teacher의 중간 레이어 히든 스테이트를 Student가 모방
    논문 수식: L_hidden = MSE(H_s * W_h, H_t)
    여기서 W_h는 Student→Teacher 차원 투영 행렬, H는 히든 스테이트

    MSE와 NCE 두 가지 방식 지원:
    - MSE: 히든 벡터 간 유클리드 거리 최소화
    - NCE: 히든 벡터를 정규화 후 코사인 유사도 기반 손실
    """

    def __init__(self, loss_type="mse"):
        """
        Args:
            loss_type: 손실 함수 유형 ("mse" 또는 "nce")
        """
        super().__init__()
        self.loss_type = loss_type

    def forward(self, student_hidden_states, teacher_hidden_states, attention_mask=None):
        """
        Args:
            student_hidden_states: Student 히든 스테이트 리스트 (투영 후)
                각 원소: [batch_size, seq_len, hidden_size]
            teacher_hidden_states: Teacher 히든 스테이트 리스트 (매핑된 레이어)
                각 원소: [batch_size, seq_len, hidden_size]
            attention_mask: [batch_size, seq_len] 마스크 (패딩 위치 무시)
        Returns:
            loss: 히든 스테이트 전이 손실 값
        """
        assert len(student_hidden_states) == len(teacher_hidden_states), \
            f"Student({len(student_hidden_states)})와 Teacher({len(teacher_hidden_states)}) 레이어 수 불일치"

        total_loss = 0.0
        num_layers = len(student_hidden_states)

        for student_hidden, teacher_hidden in zip(student_hidden_states, teacher_hidden_states):
            # Teacher 히든 스테이트는 gradient 불필요
            teacher_hidden = teacher_hidden.detach()

            if attention_mask is not None:
                # 패딩 위치 마스킹 (3D 마스크로 확장)
                mask = attention_mask.unsqueeze(-1).float()  # [batch, seq_len, 1]
                student_hidden = student_hidden * mask
                teacher_hidden = teacher_hidden * mask

            if self.loss_type == "mse":
                # MSE 손실
                loss = F.mse_loss(student_hidden, teacher_hidden)
            elif self.loss_type == "nce":
                # NCE 손실: 정규화된 코사인 유사도 기반
                # 히든 벡터를 L2 정규화 후 내적 → 코사인 유사도
                student_norm = F.normalize(student_hidden, p=2, dim=-1)
                teacher_norm = F.normalize(teacher_hidden, p=2, dim=-1)
                # 음의 코사인 유사도를 손실로 사용
                cosine_sim = (student_norm * teacher_norm).sum(dim=-1)
                loss = (1.0 - cosine_sim).mean()
            else:
                raise ValueError(f"지원하지 않는 손실 유형: {self.loss_type}")

            total_loss += loss

        return total_loss / num_layers


class PredictionDistillationLoss(nn.Module):
    """
    예측 레이어(로짓) 증류 손실
    Teacher의 소프트 타겟(soft target)을 Student가 모방
    논문 수식: L_pred = KL(σ(z_t/T) || σ(z_s/T)) * T²
    여기서 σ는 softmax, z는 로짓, T는 온도 파라미터

    온도(T) 파라미터:
    - T=1: 일반적인 softmax 출력
    - T>1: 더 부드러운(soft) 확률분포 → 더 많은 정보 전달
    """

    def __init__(self, temperature=4.0):
        """
        Args:
            temperature: 소프트 타겟 온도 (논문 기본값: 4.0)
        """
        super().__init__()
        self.temperature = temperature

    def forward(self, student_logits, teacher_logits, labels=None):
        """
        Args:
            student_logits: Student 출력 로짓 [batch_size, (seq_len,) num_classes]
            teacher_logits: Teacher 출력 로짓 [batch_size, (seq_len,) num_classes]
            labels: (선택) 하드 레이블 (마스크 위치만 계산 시 사용)
        Returns:
            loss: 예측 증류 손실 값
        """
        # Teacher 로짓은 gradient 불필요
        teacher_logits = teacher_logits.detach()

        # 온도 스케일링 후 KL divergence 계산
        student_log_prob = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_prob = F.softmax(teacher_logits / self.temperature, dim=-1)

        # KL divergence * T² (온도 보정)
        loss = F.kl_div(student_log_prob, teacher_prob, reduction="batchmean") * (self.temperature ** 2)

        return loss


class DistillVLMLoss(nn.Module):
    """
    DistillVLM 통합 증류 손실
    논문의 전체 손실 함수:
    L_total = α * L_task + β * L_attn + γ * L_hidden + δ * L_pred

    여기서:
    - L_task: 원래 태스크 손실 (CE for captioning, BCE for VQA)
    - L_attn: 어텐션 전이 손실
    - L_hidden: 히든 스테이트 전이 손실
    - L_pred: 예측/로짓 증류 손실
    - α, β, γ, δ: 각 손실의 가중치
    """

    def __init__(self, alpha=1.0, beta=1.0, gamma=1.0, delta=1.0,
                 temperature=4.0, loss_type="mse",
                 use_attention_loss=True, use_hidden_loss=True,
                 use_prediction_loss=True):
        """
        Args:
            alpha: 태스크 손실 가중치
            beta: 어텐션 전이 손실 가중치
            gamma: 히든 스테이트 전이 손실 가중치
            delta: 예측 증류 손실 가중치
            temperature: 예측 증류 온도
            loss_type: 중간 레이어 손실 유형 ("mse" 또는 "nce")
            use_attention_loss: 어텐션 손실 사용 여부
            use_hidden_loss: 히든 스테이트 손실 사용 여부
            use_prediction_loss: 예측 증류 손실 사용 여부
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

        self.use_attention_loss = use_attention_loss
        self.use_hidden_loss = use_hidden_loss
        self.use_prediction_loss = use_prediction_loss

        # 각 손실 모듈 생성
        if use_attention_loss:
            self.attention_loss = AttentionDistillationLoss(loss_type=loss_type)
        if use_hidden_loss:
            self.hidden_loss = HiddenStateDistillationLoss(loss_type=loss_type)
        if use_prediction_loss:
            self.prediction_loss = PredictionDistillationLoss(temperature=temperature)

    def _get_mapped_layers(self, student_layers, teacher_layers, student_num_layers, teacher_num_layers):
        """
        Student-Teacher 레이어 매핑을 적용하여 대응하는 레이어만 추출

        예) 6-layer Student, 12-layer Teacher:
            Student 레이어 0 → Teacher 레이어 1
            Student 레이어 1 → Teacher 레이어 3
            ...
            Student 레이어 5 → Teacher 레이어 11

        Args:
            student_layers: Student의 레이어별 출력 (튜플)
            teacher_layers: Teacher의 레이어별 출력 (튜플)
            student_num_layers: Student 레이어 수
            teacher_num_layers: Teacher 레이어 수
        Returns:
            (mapped_student, mapped_teacher): 매핑된 레이어 출력 리스트
        """
        interval = teacher_num_layers // student_num_layers
        mapped_student = []
        mapped_teacher = []

        for i in range(student_num_layers):
            teacher_idx = (i + 1) * interval - 1
            # student_layers[0]은 임베딩 출력, [1:]이 각 레이어 출력
            student_layer_idx = i + 1  # +1: 임베딩 레이어 건너뛰기
            teacher_layer_idx = teacher_idx + 1  # +1: 임베딩 레이어 건너뛰기

            if student_layer_idx < len(student_layers) and teacher_layer_idx < len(teacher_layers):
                mapped_student.append(student_layers[student_layer_idx])
                mapped_teacher.append(teacher_layers[teacher_layer_idx])

        return mapped_student, mapped_teacher

    def forward(self, student_output, teacher_output, student_num_layers, teacher_num_layers,
                attention_mask=None):
        """
        전체 증류 손실 계산

        Args:
            student_output: Student 모델 출력 딕셔너리
            teacher_output: Teacher 모델 출력 딕셔너리
            student_num_layers: Student 레이어 수
            teacher_num_layers: Teacher 레이어 수
            attention_mask: 결합된 어텐션 마스크
        Returns:
            dict: {
                "total_loss": 전체 손실,
                "task_loss": 태스크 손실,
                "attention_loss": 어텐션 손실,
                "hidden_loss": 히든 스테이트 손실,
                "prediction_loss": 예측 증류 손실,
            }
        """
        loss_dict = {}
        total_loss = 0.0

        # 1. 태스크 손실 (Student 자체 손실)
        task_loss = student_output.get("loss", torch.tensor(0.0))
        if task_loss is not None:
            total_loss += self.alpha * task_loss
            loss_dict["task_loss"] = task_loss.item()
        else:
            loss_dict["task_loss"] = 0.0

        # 2. 어텐션 전이 손실
        if self.use_attention_loss and "attentions" in student_output and "attentions" in teacher_output:
            student_attns = list(student_output["attentions"])
            teacher_attns = list(teacher_output["attentions"])

            # 레이어 매핑 적용 (어텐션에는 임베딩 레이어가 없으므로 직접 매핑)
            interval = teacher_num_layers // student_num_layers
            mapped_student_attns = []
            mapped_teacher_attns = []
            for i in range(student_num_layers):
                teacher_idx = (i + 1) * interval - 1
                if i < len(student_attns) and teacher_idx < len(teacher_attns):
                    mapped_student_attns.append(student_attns[i])
                    mapped_teacher_attns.append(teacher_attns[teacher_idx])

            if mapped_student_attns:
                attn_loss = self.attention_loss(mapped_student_attns, mapped_teacher_attns, attention_mask)
                total_loss += self.beta * attn_loss
                loss_dict["attention_loss"] = attn_loss.item()
            else:
                loss_dict["attention_loss"] = 0.0
        else:
            loss_dict["attention_loss"] = 0.0

        # 3. 히든 스테이트 전이 손실
        if self.use_hidden_loss:
            # projected_hidden_states가 있으면 사용 (Student 투영 후)
            student_hidden = student_output.get("projected_hidden_states",
                                                 student_output.get("hidden_states"))
            teacher_hidden = teacher_output.get("hidden_states")

            if student_hidden is not None and teacher_hidden is not None:
                mapped_student_hidden, mapped_teacher_hidden = self._get_mapped_layers(
                    student_hidden, teacher_hidden,
                    student_num_layers, teacher_num_layers
                )

                if mapped_student_hidden:
                    hidden_loss = self.hidden_loss(
                        mapped_student_hidden, mapped_teacher_hidden, attention_mask
                    )
                    total_loss += self.gamma * hidden_loss
                    loss_dict["hidden_loss"] = hidden_loss.item()
                else:
                    loss_dict["hidden_loss"] = 0.0
            else:
                loss_dict["hidden_loss"] = 0.0
        else:
            loss_dict["hidden_loss"] = 0.0

        # 4. 예측/로짓 증류 손실
        if self.use_prediction_loss and "logits" in student_output and "logits" in teacher_output:
            student_logits = student_output["logits"]
            teacher_logits = teacher_output["logits"]

            if student_logits is not None and teacher_logits is not None:
                pred_loss = self.prediction_loss(student_logits, teacher_logits)
                total_loss += self.delta * pred_loss
                loss_dict["prediction_loss"] = pred_loss.item()
            else:
                loss_dict["prediction_loss"] = 0.0
        else:
            loss_dict["prediction_loss"] = 0.0

        loss_dict["total_loss"] = total_loss

        return loss_dict


def create_kd_loss(args):
    """
    인자에 따라 KD 손실 모듈 생성하는 유틸리티 함수

    Args:
        args: argparse 인자 (alpha, beta, gamma, delta, temperature, loss_type 등)
    Returns:
        DistillVLMLoss: 설정된 증류 손실 모듈
    """
    return DistillVLMLoss(
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        delta=args.delta,
        temperature=args.temperature,
        loss_type=args.loss_type,
        use_attention_loss=args.use_attention_loss,
        use_hidden_loss=args.use_hidden_loss,
        use_prediction_loss=args.use_prediction_loss,
    )
