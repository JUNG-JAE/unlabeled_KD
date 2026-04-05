"""
학습/평가/추론 모듈
- Knowledge Distillation 학습 루프
- VRAM 관리: Teacher-Student 모델 번갈아 GPU에 올리기
- 평가 및 추론 함수
- 실험 1: Distillation 효과 검증
- 실험 2: 각 Loss 컴포넌트 Ablation Study
- 실험 3: MSE vs NCE 비교
"""

import os
import time
import json
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from transformers import get_linear_schedule_with_warmup
from kd import DistillVLMLoss


class VRAMManager:
    """
    VRAM 관리 클래스
    RTX A5000 (24GB VRAM) 환경에서 Teacher와 Student를 번갈아 GPU에 올리기
    - 추론 시에만 Teacher를 GPU로 이동
    - 학습 시에는 Student만 GPU에 상주
    - 필요 없을 때는 CPU/RAM으로 이동하여 VRAM 절약
    """

    def __init__(self, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.cpu_device = torch.device("cpu")

    def to_gpu(self, model):
        """모델을 GPU로 이동"""
        model.to(self.device)
        torch.cuda.empty_cache()
        return model

    def to_cpu(self, model):
        """모델을 CPU로 이동하여 VRAM 해제"""
        model.to(self.cpu_device)
        torch.cuda.empty_cache()
        return model

    def get_gpu_memory_info(self):
        """현재 GPU 메모리 사용량 반환"""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024 ** 3)
            reserved = torch.cuda.memory_reserved() / (1024 ** 3)
            total = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
            return {
                "allocated_gb": round(allocated, 2),
                "reserved_gb": round(reserved, 2),
                "total_gb": round(total, 2),
                "free_gb": round(total - allocated, 2),
            }
        return {"allocated_gb": 0, "reserved_gb": 0, "total_gb": 0, "free_gb": 0}

    def print_memory(self, tag=""):
        """GPU 메모리 사용량 출력"""
        info = self.get_gpu_memory_info()
        print(f"  [GPU 메모리 {tag}] 사용: {info['allocated_gb']:.2f}GB / "
              f"전체: {info['total_gb']:.2f}GB / "
              f"여유: {info['free_gb']:.2f}GB")


def train_with_distillation(teacher_model, student_model, train_loader, val_loader,
                            kd_loss_fn, args, device="cuda"):
    """
    Knowledge Distillation 학습 루프

    VRAM 관리 전략:
    1. Teacher를 GPU로 올려서 forward pass → 출력 저장
    2. Teacher를 CPU로 이동
    3. Student를 GPU로 올려서 forward pass + backward pass
    4. 반복

    Args:
        teacher_model: Teacher 모델 (OSCAR)
        student_model: Student 모델 (DistillVLM)
        train_loader: 학습 데이터 로더
        val_loader: 검증 데이터 로더
        kd_loss_fn: KD 손실 함수
        args: 학습 하이퍼파라미터
        device: GPU 디바이스
    """
    vram_mgr = VRAMManager(device)
    device = vram_mgr.device

    # Teacher는 평가 모드 고정 (학습하지 않음)
    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False

    # Student 옵티마이저 및 스케줄러 설정
    optimizer = AdamW(
        student_model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    total_steps = len(train_loader) * args.num_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # Mixed Precision Training (VRAM 절약)
    scaler = GradScaler(enabled=args.fp16)

    # 학습 기록
    train_history = []
    best_val_metric = float("inf")
    best_model_path = os.path.join(args.output_dir, "best_student_model.pt")

    print("=" * 60)
    print("[학습 시작] Knowledge Distillation")
    print(f"  에폭 수: {args.num_epochs}")
    print(f"  배치 크기: {args.batch_size}")
    print(f"  학습률: {args.learning_rate}")
    print(f"  손실 유형: {args.loss_type}")
    print(f"  FP16: {args.fp16}")
    print(f"  VRAM 스왑 모드: {args.vram_swap}")
    print("=" * 60)

    teacher_num_layers = teacher_model.get_num_layers()
    student_num_layers = student_model.get_num_layers()

    for epoch in range(args.num_epochs):
        student_model.train()
        epoch_losses = {"total_loss": 0, "task_loss": 0, "attention_loss": 0,
                        "hidden_loss": 0, "prediction_loss": 0}
        num_batches = 0
        epoch_start = time.time()

        for batch_idx, batch in enumerate(train_loader):
            # 배치 데이터를 GPU로 이동
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            visual_feats = batch["visual_feats"].to(device)
            visual_attention_mask = batch["visual_attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # === Teacher Forward Pass ===
            if args.vram_swap:
                # VRAM 스왑 모드: Teacher를 GPU로 이동
                vram_mgr.to_gpu(teacher_model)

            with torch.no_grad():
                with autocast(enabled=args.fp16):
                    teacher_output = teacher_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids,
                        visual_feats=visual_feats,
                        visual_attention_mask=visual_attention_mask,
                        labels=labels,
                    )

            # Teacher 출력을 CPU로 저장 (VRAM 절약)
            if args.vram_swap:
                teacher_output_cpu = {}
                for key, val in teacher_output.items():
                    if isinstance(val, torch.Tensor):
                        teacher_output_cpu[key] = val.detach().cpu()
                    elif isinstance(val, tuple):
                        teacher_output_cpu[key] = tuple(v.detach().cpu() for v in val)
                    else:
                        teacher_output_cpu[key] = val

                # Teacher를 CPU로 이동
                vram_mgr.to_cpu(teacher_model)
                # Student를 GPU로 이동
                vram_mgr.to_gpu(student_model)

                # Teacher 출력을 다시 GPU로 이동
                teacher_output_gpu = {}
                for key, val in teacher_output_cpu.items():
                    if isinstance(val, torch.Tensor):
                        teacher_output_gpu[key] = val.to(device)
                    elif isinstance(val, tuple):
                        teacher_output_gpu[key] = tuple(v.to(device) for v in val)
                    else:
                        teacher_output_gpu[key] = val
                teacher_output = teacher_output_gpu
            else:
                # 스왑 모드가 아닌 경우, Student도 GPU에 유지
                student_model.to(device)

            # === Student Forward + Backward Pass ===
            optimizer.zero_grad()

            with autocast(enabled=args.fp16):
                student_output = student_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    visual_feats=visual_feats,
                    visual_attention_mask=visual_attention_mask,
                    labels=labels,
                )

                # 결합된 어텐션 마스크 생성 (텍스트 + 시각적)
                combined_attention_mask = torch.cat(
                    [attention_mask, visual_attention_mask], dim=1
                )

                # KD 손실 계산
                loss_dict = kd_loss_fn(
                    student_output, teacher_output,
                    student_num_layers, teacher_num_layers,
                    attention_mask=combined_attention_mask,
                )

            total_loss = loss_dict["total_loss"]

            # Backward pass
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student_model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # 손실 기록
            for key in epoch_losses:
                if key in loss_dict:
                    val = loss_dict[key]
                    epoch_losses[key] += val if isinstance(val, float) else val.item()
            num_batches += 1

            # 주기적 로그 출력
            if (batch_idx + 1) % args.log_interval == 0:
                avg_loss = epoch_losses["total_loss"] / num_batches
                lr = scheduler.get_last_lr()[0]
                print(f"  [에폭 {epoch+1}/{args.num_epochs}] "
                      f"배치 {batch_idx+1}/{len(train_loader)} | "
                      f"손실: {avg_loss:.4f} | 학습률: {lr:.2e}")

        # 에폭 종료
        epoch_time = time.time() - epoch_start
        avg_losses = {k: v / max(num_batches, 1) for k, v in epoch_losses.items()}

        print(f"\n[에폭 {epoch+1} 완료] ({epoch_time:.1f}초)")
        print(f"  전체 손실: {avg_losses['total_loss']:.4f}")
        print(f"  태스크 손실: {avg_losses['task_loss']:.4f}")
        print(f"  어텐션 손실: {avg_losses['attention_loss']:.4f}")
        print(f"  히든 손실: {avg_losses['hidden_loss']:.4f}")
        print(f"  예측 손실: {avg_losses['prediction_loss']:.4f}")
        vram_mgr.print_memory("학습 후")

        # 검증
        if val_loader is not None:
            if args.vram_swap:
                vram_mgr.to_gpu(student_model)
            val_loss = evaluate(student_model, val_loader, args, device)
            print(f"  검증 손실: {val_loss:.4f}")

            # 최적 모델 저장
            if val_loss < best_val_metric:
                best_val_metric = val_loss
                os.makedirs(args.output_dir, exist_ok=True)
                torch.save(student_model.state_dict(), best_model_path)
                print(f"  → 최적 모델 저장됨: {best_model_path}")

            avg_losses["val_loss"] = val_loss

        train_history.append(avg_losses)

    # 학습 기록 저장
    os.makedirs(args.output_dir, exist_ok=True)
    history_path = os.path.join(args.output_dir, "train_history.json")
    with open(history_path, "w") as f:
        json.dump(train_history, f, indent=2)
    print(f"\n[학습 완료] 기록 저장: {history_path}")

    return train_history


def evaluate(model, data_loader, args, device="cuda"):
    """
    모델 평가 (검증/테스트)

    Args:
        model: 평가할 모델
        data_loader: 평가 데이터 로더
        args: 설정
        device: 디바이스
    Returns:
        평균 손실 값
    """
    model.eval()
    model.to(device)
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            visual_feats = batch["visual_feats"].to(device)
            visual_attention_mask = batch["visual_attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with autocast(enabled=args.fp16):
                output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    visual_feats=visual_feats,
                    visual_attention_mask=visual_attention_mask,
                    labels=labels,
                )

            if output["loss"] is not None:
                total_loss += output["loss"].item()
            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss


def evaluate_vqa_accuracy(model, data_loader, answer_idx_to_str, device="cuda"):
    """
    VQA 정확도 평가
    VQA 2.0 정확도 공식: Acc = min(n/3, 1) (n = 해당 정답을 선택한 어노테이터 수)

    Args:
        model: 평가할 모델
        data_loader: VQA 데이터 로더
        answer_idx_to_str: 정답 인덱스→문자열 매핑
        device: 디바이스
    Returns:
        정확도 (0~1)
    """
    model.eval()
    model.to(device)
    total_score = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            visual_feats = batch["visual_feats"].to(device)
            visual_attention_mask = batch["visual_attention_mask"].to(device)
            labels = batch["labels"].to(device)

            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                visual_feats=visual_feats,
                visual_attention_mask=visual_attention_mask,
            )

            # 예측: 가장 높은 로짓의 인덱스
            predictions = output["logits"].argmax(dim=-1)

            # VQA 점수 계산
            for i, pred_idx in enumerate(predictions):
                pred_idx = pred_idx.item()
                # labels는 소프트 레이블: 해당 정답의 점수가 VQA accuracy
                if pred_idx < labels.size(1):
                    score = labels[i, pred_idx].item()
                    total_score += min(score, 1.0)
                total_samples += 1

    accuracy = total_score / max(total_samples, 1)
    return accuracy


def inference(model, data_loader, tokenizer=None, task="captioning", device="cuda"):
    """
    모델 추론

    Args:
        model: 추론할 모델
        data_loader: 데이터 로더
        tokenizer: 토크나이저 (캡셔닝 디코딩용)
        task: 태스크 유형
        device: 디바이스
    Returns:
        predictions: 예측 결과 리스트
    """
    model.eval()
    model.to(device)
    predictions = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            visual_feats = batch["visual_feats"].to(device)
            visual_attention_mask = batch["visual_attention_mask"].to(device)

            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                visual_feats=visual_feats,
                visual_attention_mask=visual_attention_mask,
            )

            if task == "captioning" and tokenizer is not None:
                # 캡셔닝: 토큰 ID → 텍스트 변환
                pred_ids = output["logits"].argmax(dim=-1)
                for i in range(pred_ids.size(0)):
                    tokens = tokenizer.decode(pred_ids[i], skip_special_tokens=True)
                    predictions.append({
                        "image_id": batch["image_id"][i].item() if torch.is_tensor(batch["image_id"][i]) else batch["image_id"][i],
                        "caption": tokens,
                    })
            elif task == "vqa":
                # VQA: 정답 인덱스
                pred_ids = output["logits"].argmax(dim=-1)
                for i in range(pred_ids.size(0)):
                    predictions.append({
                        "question_id": batch["question_id"][i].item() if torch.is_tensor(batch["question_id"][i]) else batch["question_id"][i],
                        "answer_idx": pred_ids[i].item(),
                    })

    return predictions


# ======================================================================
# 실험 구현
# ======================================================================

def run_experiment1_distillation_effect(teacher_model, student_model_distilled,
                                        student_model_baseline, val_loader, args, device="cuda"):
    """
    실험 1: Distillation이 실제로 성능을 유지하면서 모델을 줄이는지 검증

    비교 대상:
    1. Teacher (OSCAR, 12-layer): 원본 성능 기준
    2. Student (DistillVLM, 6-layer) + KD: Distillation 적용
    3. Student (DistillVLM, 6-layer) baseline: Distillation 미적용 (직접 학습)

    측정 지표:
    - 검증 손실
    - 파라미터 수
    - 추론 속도
    """
    print("\n" + "=" * 60)
    print("[실험 1] Distillation 효과 검증")
    print("=" * 60)

    results = {}

    # 1. Teacher 성능 측정
    print("\n--- Teacher (OSCAR, 12-layer) ---")
    teacher_model.to(device)
    teacher_loss = evaluate(teacher_model, val_loader, args, device)
    teacher_params = sum(p.numel() for p in teacher_model.parameters())
    teacher_speed = measure_inference_speed(teacher_model, val_loader, device)
    if args.vram_swap:
        VRAMManager(device).to_cpu(teacher_model)

    results["teacher"] = {
        "loss": teacher_loss,
        "params": teacher_params,
        "speed_ms": teacher_speed,
    }
    print(f"  손실: {teacher_loss:.4f}")
    print(f"  파라미터 수: {teacher_params:,}")
    print(f"  추론 속도: {teacher_speed:.1f} ms/배치")

    # 2. Student + KD 성능 측정
    print("\n--- Student + KD (DistillVLM, 6-layer) ---")
    student_kd_loss = evaluate(student_model_distilled, val_loader, args, device)
    student_kd_params = sum(p.numel() for p in student_model_distilled.parameters())
    student_kd_speed = measure_inference_speed(student_model_distilled, val_loader, device)

    results["student_kd"] = {
        "loss": student_kd_loss,
        "params": student_kd_params,
        "speed_ms": student_kd_speed,
    }
    print(f"  손실: {student_kd_loss:.4f}")
    print(f"  파라미터 수: {student_kd_params:,} ({student_kd_params/teacher_params*100:.1f}%)")
    print(f"  추론 속도: {student_kd_speed:.1f} ms/배치 ({teacher_speed/student_kd_speed:.1f}x 빠름)")

    # 3. Student baseline 성능 측정 (KD 미적용)
    print("\n--- Student Baseline (KD 미적용, 6-layer) ---")
    baseline_loss = evaluate(student_model_baseline, val_loader, args, device)
    baseline_params = sum(p.numel() for p in student_model_baseline.parameters())

    results["student_baseline"] = {
        "loss": baseline_loss,
        "params": baseline_params,
    }
    print(f"  손실: {baseline_loss:.4f}")
    print(f"  KD 적용 대비 손실 차이: {baseline_loss - student_kd_loss:.4f}")

    # 결과 요약
    print("\n--- 실험 1 요약 ---")
    print(f"  Teacher 대비 Student+KD 손실 차이: {student_kd_loss - teacher_loss:.4f}")
    print(f"  모델 크기 압축률: {teacher_params / student_kd_params:.1f}x")
    print(f"  추론 속도 향상: {teacher_speed / student_kd_speed:.1f}x")
    print(f"  KD 적용 효과 (baseline 대비): {baseline_loss - student_kd_loss:.4f} 손실 감소")

    return results


def run_experiment2_ablation_study(teacher_model, train_loader, val_loader, args, device="cuda"):
    """
    실험 2: 각 Distillation Loss 컴포넌트의 효과 검증 (Ablation Study)

    비교 설정:
    1. Task Loss만 (KD 없음)
    2. Task + Attention Distillation
    3. Task + Hidden State Distillation
    4. Task + Prediction Distillation
    5. Task + Attention + Hidden (Prediction 제외)
    6. Task + Attention + Prediction (Hidden 제외)
    7. Task + Hidden + Prediction (Attention 제외)
    8. 전체 (Task + Attention + Hidden + Prediction)
    """
    from student import create_student

    print("\n" + "=" * 60)
    print("[실험 2] Ablation Study - 각 Distillation Loss 효과 검증")
    print("=" * 60)

    # Ablation 설정 목록
    ablation_configs = [
        {"name": "Task Only (No KD)",         "attn": False, "hidden": False, "pred": False},
        {"name": "Task + Attn",               "attn": True,  "hidden": False, "pred": False},
        {"name": "Task + Hidden",             "attn": False, "hidden": True,  "pred": False},
        {"name": "Task + Pred",               "attn": False, "hidden": False, "pred": True},
        {"name": "Task + Attn + Hidden",      "attn": True,  "hidden": True,  "pred": False},
        {"name": "Task + Attn + Pred",        "attn": True,  "hidden": False, "pred": True},
        {"name": "Task + Hidden + Pred",      "attn": False, "hidden": True,  "pred": True},
        {"name": "Full (Attn+Hidden+Pred)",   "attn": True,  "hidden": True,  "pred": True},
    ]

    results = {}

    for config in ablation_configs:
        print(f"\n--- {config['name']} ---")

        # 새 Student 모델 생성 (매번 초기화)
        student = create_student(
            num_hidden_layers=args.student_num_layers,
            task=args.task,
            num_labels=args.num_labels,
            visual_feat_dim=args.visual_feat_dim,
        )

        # KD 손실 설정
        kd_loss = DistillVLMLoss(
            alpha=args.alpha,
            beta=args.beta if config["attn"] else 0.0,
            gamma=args.gamma if config["hidden"] else 0.0,
            delta=args.delta if config["pred"] else 0.0,
            temperature=args.temperature,
            loss_type=args.loss_type,
            use_attention_loss=config["attn"],
            use_hidden_loss=config["hidden"],
            use_prediction_loss=config["pred"],
        )

        # 학습 (축소된 에폭으로 ablation 수행)
        ablation_args = type(args)()
        for attr in vars(args):
            setattr(ablation_args, attr, getattr(args, attr))
        ablation_args.num_epochs = max(args.ablation_epochs, 1)

        history = train_with_distillation(
            teacher_model, student, train_loader, val_loader,
            kd_loss, ablation_args, device
        )

        # 최종 검증 성능
        val_loss = evaluate(student, val_loader, ablation_args, device)
        results[config["name"]] = {
            "val_loss": val_loss,
            "config": config,
            "history": history,
        }
        print(f"  최종 검증 손실: {val_loss:.4f}")

        # 메모리 해제
        del student
        torch.cuda.empty_cache()

    # 결과 요약
    print("\n--- 실험 2 요약 (Ablation Study) ---")
    print(f"{'설정':<35} {'검증 손실':<12}")
    print("-" * 47)
    for name, result in sorted(results.items(), key=lambda x: x[1]["val_loss"]):
        print(f"  {name:<33} {result['val_loss']:.4f}")

    return results


def run_experiment3_mse_vs_nce(teacher_model, train_loader, val_loader, args, device="cuda"):
    """
    실험 3: MSE vs NCE 비교 실험

    논문에서 중간 표현(Attention, Hidden State) 전이 시
    MSE와 NCE(Normalized Cross-Entropy) 손실을 비교
    - MSE: 직접적 유클리드 거리 기반
    - NCE: 정규화 후 확률분포 기반 (더 유연한 표현 학습 가능)
    """
    from student import create_student

    print("\n" + "=" * 60)
    print("[실험 3] MSE vs NCE 비교")
    print("=" * 60)

    results = {}

    for loss_type in ["mse", "nce"]:
        print(f"\n--- 손실 유형: {loss_type.upper()} ---")

        # 새 Student 모델 생성
        student = create_student(
            num_hidden_layers=args.student_num_layers,
            task=args.task,
            num_labels=args.num_labels,
            visual_feat_dim=args.visual_feat_dim,
        )

        # KD 손실 (loss_type만 변경)
        kd_loss = DistillVLMLoss(
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            delta=args.delta,
            temperature=args.temperature,
            loss_type=loss_type,
            use_attention_loss=True,
            use_hidden_loss=True,
            use_prediction_loss=True,
        )

        # 학습
        history = train_with_distillation(
            teacher_model, student, train_loader, val_loader,
            kd_loss, args, device
        )

        # 최종 평가
        val_loss = evaluate(student, val_loader, args, device)
        results[loss_type] = {
            "val_loss": val_loss,
            "history": history,
        }
        print(f"  최종 검증 손실: {val_loss:.4f}")

        # 모델 저장
        save_path = os.path.join(args.output_dir, f"student_{loss_type}.pt")
        os.makedirs(args.output_dir, exist_ok=True)
        torch.save(student.state_dict(), save_path)
        print(f"  모델 저장: {save_path}")

        del student
        torch.cuda.empty_cache()

    # 결과 비교
    print("\n--- 실험 3 요약 (MSE vs NCE) ---")
    mse_loss = results["mse"]["val_loss"]
    nce_loss = results["nce"]["val_loss"]
    print(f"  MSE 검증 손실: {mse_loss:.4f}")
    print(f"  NCE 검증 손실: {nce_loss:.4f}")
    print(f"  차이 (MSE - NCE): {mse_loss - nce_loss:.4f}")
    better = "NCE" if nce_loss < mse_loss else "MSE"
    print(f"  → {better}가 더 좋은 성능을 보임")

    return results


def measure_inference_speed(model, data_loader, device="cuda", num_batches=10):
    """
    추론 속도 측정 (ms/배치)

    Args:
        model: 측정할 모델
        data_loader: 데이터 로더
        device: 디바이스
        num_batches: 측정할 배치 수
    Returns:
        평균 추론 시간 (ms/배치)
    """
    model.eval()
    model.to(device)
    times = []

    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            if i >= num_batches:
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            visual_feats = batch["visual_feats"].to(device)
            visual_attention_mask = batch["visual_attention_mask"].to(device)

            # GPU 동기화
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.time()

            _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                visual_feats=visual_feats,
                visual_attention_mask=visual_attention_mask,
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.time()

            times.append((end - start) * 1000)  # ms

    avg_time = sum(times) / max(len(times), 1)
    return avg_time


def train_baseline(student_model, train_loader, val_loader, args, device="cuda"):
    """
    Baseline 학습 (KD 없이 직접 학습)
    실험 1에서 비교 기준으로 사용

    Args:
        student_model: Student 모델
        train_loader: 학습 데이터 로더
        val_loader: 검증 데이터 로더
        args: 학습 하이퍼파라미터
        device: 디바이스
    Returns:
        학습 기록
    """
    print("\n[Baseline 학습] KD 없이 Student 직접 학습")
    student_model.to(device)

    optimizer = AdamW(
        student_model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_steps = len(train_loader) * args.num_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = GradScaler(enabled=args.fp16)

    train_history = []

    for epoch in range(args.num_epochs):
        student_model.train()
        total_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            visual_feats = batch["visual_feats"].to(device)
            visual_attention_mask = batch["visual_attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            with autocast(enabled=args.fp16):
                output = student_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    visual_feats=visual_feats,
                    visual_attention_mask=visual_attention_mask,
                    labels=labels,
                )
                loss = output["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student_model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        val_loss = evaluate(student_model, val_loader, args, device) if val_loader else None

        print(f"  [Baseline 에폭 {epoch+1}] 학습 손실: {avg_loss:.4f}" +
              (f" | 검증 손실: {val_loss:.4f}" if val_loss else ""))

        train_history.append({"train_loss": avg_loss, "val_loss": val_loss})

    return train_history
