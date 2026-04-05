"""
메인 실행 파일
- 논문 "Compressing Visual-linguistic Model via Knowledge Distillation" 구현
- Teacher: OSCAR (BERT-base 기반 12-layer VLP 모델)
- Student: DistillVLM (경량 6-layer 또는 4-layer 모델)
- 데이터셋: COCO Captions, VQA 2.0

실행 예시:
    # 실험 1: Distillation 효과 검증
    python main.py --experiment 1 --task captioning --data_dir ./data/coco

    # 실험 2: Ablation Study
    python main.py --experiment 2 --task captioning --data_dir ./data/coco

    # 실험 3: MSE vs NCE 비교
    python main.py --experiment 3 --task captioning --data_dir ./data/coco

    # 전체 실험 실행
    python main.py --experiment all --task captioning --data_dir ./data/coco

    # VRAM 스왑 모드 (24GB VRAM 부족 시)
    python main.py --experiment 1 --vram_swap --batch_size 8

    # Teacher 양자화 (추가 VRAM 절약)
    python main.py --experiment 1 --quantize_teacher --batch_size 16
"""

import os
import argparse
import json
import torch
import random
import numpy as np

from data_loader import (
    COCOCaptionDataset, VQADataset, create_dataloader,
    get_tokenizer, build_answer_vocab,
    download_coco_karpathy, download_vqa,
)
from teacher import load_oscar_teacher
from student import create_student
from kd import create_kd_loss, DistillVLMLoss
from learning import (
    train_with_distillation, evaluate, train_baseline,
    run_experiment1_distillation_effect,
    run_experiment2_ablation_study,
    run_experiment3_mse_vs_nce,
)


def set_seed(seed):
    """재현성을 위한 시드 설정"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_args():
    """커맨드라인 인자 파서"""
    parser = argparse.ArgumentParser(
        description="DistillVLM: Visual-linguistic Model Knowledge Distillation"
    )

    # === 실험 설정 ===
    parser.add_argument("--experiment", type=str, default="1",
                        choices=["1", "2", "3", "all"],
                        help="실험 번호 (1: KD 효과, 2: Ablation, 3: MSE vs NCE, all: 전체)")
    parser.add_argument("--task", type=str, default="captioning",
                        choices=["captioning", "vqa"],
                        help="태스크 유형 (captioning: 이미지 캡셔닝, vqa: 시각적 질의응답)")

    # === 데이터 경로 ===
    parser.add_argument("--data_dir", type=str, default="./data/coco",
                        help="데이터 디렉토리 경로")
    parser.add_argument("--coco_ann_file", type=str, default=None,
                        help="COCO Karpathy split JSON 파일 경로")
    parser.add_argument("--features_dir", type=str, default=None,
                        help="Bottom-Up 시각적 특징 디렉토리")
    parser.add_argument("--object_tags_file", type=str, default=None,
                        help="OSCAR 객체 태그 파일 경로")
    parser.add_argument("--vqa_questions_file", type=str, default=None,
                        help="VQA 질문 파일 경로")
    parser.add_argument("--vqa_annotations_file", type=str, default=None,
                        help="VQA 어노테이션 파일 경로")
    parser.add_argument("--answer_vocab_file", type=str, default=None,
                        help="VQA 정답 어휘 파일 경로")

    # === 모델 설정 ===
    parser.add_argument("--teacher_pretrained", type=str, default=None,
                        help="Teacher 사전학습 가중치 경로 (None: bert-base-uncased)")
    parser.add_argument("--student_num_layers", type=int, default=6,
                        help="Student 모델 레이어 수 (논문: 6 또는 4)")
    parser.add_argument("--visual_feat_dim", type=int, default=2048,
                        help="시각적 특징 차원 (Bottom-Up: 2048)")
    parser.add_argument("--max_seq_len", type=int, default=70,
                        help="최대 텍스트 시퀀스 길이")
    parser.add_argument("--max_regions", type=int, default=36,
                        help="이미지당 최대 영역 수")
    parser.add_argument("--num_labels", type=int, default=3129,
                        help="VQA 정답 수 (기본 3129)")

    # === 학습 하이퍼파라미터 ===
    parser.add_argument("--num_epochs", type=int, default=10,
                        help="학습 에폭 수")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="배치 크기 (VRAM 부족 시 줄일 것)")
    parser.add_argument("--learning_rate", type=float, default=5e-5,
                        help="학습률")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="가중치 감쇠")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="워밍업 비율")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                        help="그래디언트 클리핑 최대 노름")
    parser.add_argument("--ablation_epochs", type=int, default=5,
                        help="Ablation Study 에폭 수 (전체보다 적게)")

    # === KD 손실 설정 ===
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="태스크 손실 가중치")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="어텐션 전이 손실 가중치")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="히든 스테이트 전이 손실 가중치")
    parser.add_argument("--delta", type=float, default=1.0,
                        help="예측 증류 손실 가중치")
    parser.add_argument("--temperature", type=float, default=4.0,
                        help="예측 증류 온도 파라미터")
    parser.add_argument("--loss_type", type=str, default="mse",
                        choices=["mse", "nce"],
                        help="중간 레이어 손실 유형 (mse 또는 nce)")
    parser.add_argument("--use_attention_loss", type=bool, default=True,
                        help="어텐션 전이 손실 사용 여부")
    parser.add_argument("--use_hidden_loss", type=bool, default=True,
                        help="히든 스테이트 전이 손실 사용 여부")
    parser.add_argument("--use_prediction_loss", type=bool, default=True,
                        help="예측 증류 손실 사용 여부")

    # === VRAM 관리 ===
    parser.add_argument("--vram_swap", action="store_true",
                        help="Teacher-Student VRAM 스왑 모드 (24GB VRAM 부족 시)")
    parser.add_argument("--quantize_teacher", action="store_true",
                        help="Teacher 모델 INT8 양자화 (추가 VRAM 절약)")
    parser.add_argument("--fp16", action="store_true", default=True,
                        help="FP16 Mixed Precision Training")
    parser.add_argument("--no_fp16", action="store_false", dest="fp16",
                        help="FP16 비활성화")

    # === 기타 설정 ===
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="결과 저장 디렉토리")
    parser.add_argument("--seed", type=int, default=42,
                        help="랜덤 시드")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="데이터 로더 워커 수")
    parser.add_argument("--log_interval", type=int, default=50,
                        help="로그 출력 간격 (배치 단위)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="디바이스 (cuda 또는 cpu)")
    parser.add_argument("--download_data", action="store_true",
                        help="데이터 다운로드 안내 출력")

    args = parser.parse_args()

    # 기본 경로 설정
    if args.coco_ann_file is None:
        args.coco_ann_file = os.path.join(args.data_dir, "dataset_coco.json")
    if args.features_dir is None:
        args.features_dir = os.path.join(args.data_dir, "features")
    if args.object_tags_file is None:
        args.object_tags_file = os.path.join(args.data_dir, "object_tags.json")
    if args.vqa_questions_file is None:
        args.vqa_questions_file = os.path.join(args.data_dir, "v2_OpenEnded_mscoco_train2014_questions.json")
    if args.vqa_annotations_file is None:
        args.vqa_annotations_file = os.path.join(args.data_dir, "v2_mscoco_train2014_annotations.json")
    if args.answer_vocab_file is None:
        args.answer_vocab_file = os.path.join(args.data_dir, "answer_vocab.json")

    return args


def load_data(args, tokenizer):
    """
    태스크에 따라 데이터셋과 데이터 로더 생성

    Returns:
        (train_loader, val_loader, test_loader)
    """
    if args.task == "captioning":
        print("[데이터] COCO Captions 데이터셋 로드 중...")
        train_dataset = COCOCaptionDataset(
            ann_file=args.coco_ann_file,
            features_dir=args.features_dir,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            max_regions=args.max_regions,
            split="train",
            object_tags_file=args.object_tags_file,
        )
        val_dataset = COCOCaptionDataset(
            ann_file=args.coco_ann_file,
            features_dir=args.features_dir,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            max_regions=args.max_regions,
            split="val",
            object_tags_file=args.object_tags_file,
        )
    elif args.task == "vqa":
        print("[데이터] VQA 2.0 데이터셋 로드 중...")

        # 정답 어휘가 없으면 생성
        if not os.path.exists(args.answer_vocab_file):
            print("[데이터] 정답 어휘 파일이 없습니다. 생성 중...")
            build_answer_vocab(args.vqa_annotations_file, args.answer_vocab_file)

        train_dataset = VQADataset(
            questions_file=args.vqa_questions_file,
            annotations_file=args.vqa_annotations_file,
            features_dir=args.features_dir,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            max_regions=args.max_regions,
            split="train",
            object_tags_file=args.object_tags_file,
            answer_vocab_file=args.answer_vocab_file,
        )
        val_dataset = VQADataset(
            questions_file=args.vqa_questions_file.replace("train", "val"),
            annotations_file=args.vqa_annotations_file.replace("train", "val"),
            features_dir=args.features_dir,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            max_regions=args.max_regions,
            split="val",
            object_tags_file=args.object_tags_file,
            answer_vocab_file=args.answer_vocab_file,
        )
    else:
        raise ValueError(f"지원하지 않는 태스크: {args.task}")

    train_loader = create_dataloader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers
    )
    val_loader = create_dataloader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers
    )

    return train_loader, val_loader


def main():
    args = parse_args()

    # 데이터 다운로드 안내
    if args.download_data:
        download_coco_karpathy(args.data_dir)
        download_vqa(args.data_dir)
        return

    # 시드 설정
    set_seed(args.seed)

    # 디바이스 설정
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        print(f"[GPU] {gpu_name} ({gpu_mem:.1f}GB)")
    else:
        print("[경고] CUDA를 사용할 수 없습니다. CPU 모드로 실행합니다.")
        args.vram_swap = False

    # 출력 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)

    # 토크나이저 로드
    tokenizer = get_tokenizer("bert-base-uncased")

    # 데이터 로드
    print("\n[1/4] 데이터 로드 중...")
    train_loader, val_loader = load_data(args, tokenizer)

    # Teacher 모델 로드
    print("\n[2/4] Teacher 모델 (OSCAR) 로드 중...")
    teacher_model = load_oscar_teacher(
        task=args.task,
        num_labels=args.num_labels if args.task == "vqa" else None,
        pretrained_path=args.teacher_pretrained,
        visual_feat_dim=args.visual_feat_dim,
        quantize=args.quantize_teacher,
    )

    # Student 모델 생성
    print("\n[3/4] Student 모델 (DistillVLM) 생성 중...")
    student_model = create_student(
        num_hidden_layers=args.student_num_layers,
        task=args.task,
        num_labels=args.num_labels if args.task == "vqa" else None,
        visual_feat_dim=args.visual_feat_dim,
    )

    # KD 손실 생성
    print("\n[4/4] Knowledge Distillation 손실 설정 중...")
    kd_loss_fn = create_kd_loss(args)
    print(f"  손실 유형: {args.loss_type}")
    print(f"  가중치: α={args.alpha}, β={args.beta}, γ={args.gamma}, δ={args.delta}")
    print(f"  온도: T={args.temperature}")

    # 설정 저장
    config_path = os.path.join(args.output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f"\n[설정 저장] {config_path}")

    # === 실험 실행 ===
    all_results = {}

    if args.experiment in ["1", "all"]:
        print("\n" + "=" * 60)
        print("실험 1: Distillation 효과 검증")
        print("=" * 60)

        # KD로 Student 학습
        print("\n--- Student + KD 학습 ---")
        kd_history = train_with_distillation(
            teacher_model, student_model, train_loader, val_loader,
            kd_loss_fn, args, device
        )

        # Baseline Student 학습 (KD 없이)
        print("\n--- Baseline Student 학습 (KD 없음) ---")
        baseline_student = create_student(
            num_hidden_layers=args.student_num_layers,
            task=args.task,
            num_labels=args.num_labels if args.task == "vqa" else None,
            visual_feat_dim=args.visual_feat_dim,
        )
        baseline_history = train_baseline(
            baseline_student, train_loader, val_loader, args, device
        )

        # 실험 1 결과 비교
        exp1_results = run_experiment1_distillation_effect(
            teacher_model, student_model, baseline_student,
            val_loader, args, device
        )
        all_results["experiment1"] = exp1_results

        del baseline_student
        torch.cuda.empty_cache()

    if args.experiment in ["2", "all"]:
        exp2_results = run_experiment2_ablation_study(
            teacher_model, train_loader, val_loader, args, device
        )
        all_results["experiment2"] = exp2_results

    if args.experiment in ["3", "all"]:
        exp3_results = run_experiment3_mse_vs_nce(
            teacher_model, train_loader, val_loader, args, device
        )
        all_results["experiment3"] = exp3_results

    # 전체 결과 저장
    results_path = os.path.join(args.output_dir, "experiment_results.json")

    # JSON 직렬화를 위한 변환
    def make_serializable(obj):
        if isinstance(obj, (torch.Tensor, np.ndarray)):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        return obj

    with open(results_path, "w") as f:
        json.dump(make_serializable(all_results), f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"[완료] 모든 실험 결과 저장: {results_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
