"""
데이터 로더 모듈
- COCO Captions 데이터셋 로딩 및 전처리
- VQA 2.0 데이터셋 로딩 및 전처리
- 이미지 특징(Bottom-Up Attention Features) 처리
"""

import os
import json
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from PIL import Image
from torchvision import transforms


class BottomUpFeaturesLoader:
    """
    Bottom-Up Attention 특징을 로드하는 클래스
    Faster R-CNN으로 추출된 이미지 영역 특징 (각 이미지당 최대 36개 영역)
    논문에서 OSCAR가 사용하는 시각적 특징과 동일한 형식
    """

    def __init__(self, features_dir, max_regions=36, feature_dim=2054):
        """
        Args:
            features_dir: Bottom-Up 특징이 저장된 디렉토리 경로
            max_regions: 이미지당 최대 영역 수 (기본값 36)
            feature_dim: 특징 벡터 차원 (2048 시각 + 6 위치 = 2054)
        """
        self.features_dir = features_dir
        self.max_regions = max_regions
        self.feature_dim = feature_dim

    def load_features(self, image_id):
        """
        특정 이미지의 Bottom-Up 특징을 로드
        .npy 파일 또는 .tsv 파일에서 로드 가능
        """
        # .npy 파일에서 로드 시도
        npy_path = os.path.join(self.features_dir, f"{image_id}.npy")
        if os.path.exists(npy_path):
            features = np.load(npy_path, allow_pickle=True).item()
            visual_feats = features.get("features", np.zeros((self.max_regions, 2048)))
            boxes = features.get("boxes", np.zeros((self.max_regions, 4)))
            num_boxes = features.get("num_boxes", self.max_regions)
        else:
            # 특징이 없는 경우 제로 벡터로 대체
            visual_feats = np.zeros((self.max_regions, 2048), dtype=np.float32)
            boxes = np.zeros((self.max_regions, 4), dtype=np.float32)
            num_boxes = self.max_regions

        # 영역 수를 max_regions로 패딩/잘라내기
        if visual_feats.shape[0] > self.max_regions:
            visual_feats = visual_feats[:self.max_regions]
            boxes = boxes[:self.max_regions]
        elif visual_feats.shape[0] < self.max_regions:
            pad_size = self.max_regions - visual_feats.shape[0]
            visual_feats = np.vstack([visual_feats, np.zeros((pad_size, 2048), dtype=np.float32)])
            boxes = np.vstack([boxes, np.zeros((pad_size, 4), dtype=np.float32)])

        return {
            "visual_feats": torch.tensor(visual_feats, dtype=torch.float32),
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "num_boxes": min(num_boxes, self.max_regions)
        }


class COCOCaptionDataset(Dataset):
    """
    COCO Captions 데이터셋
    논문에서 이미지 캡셔닝 태스크에 사용
    Karpathy split을 사용하여 학습/검증/테스트 분할
    """

    def __init__(self, ann_file, features_dir, tokenizer, max_seq_len=70,
                 max_regions=36, split="train", object_tags_file=None):
        """
        Args:
            ann_file: COCO 캡션 어노테이션 파일 경로 (Karpathy split JSON)
            features_dir: Bottom-Up 시각적 특징 디렉토리
            tokenizer: BERT 토크나이저
            max_seq_len: 최대 텍스트 시퀀스 길이
            max_regions: 이미지당 최대 영역 수
            split: 데이터 분할 ("train", "val", "test")
            object_tags_file: 객체 태그 파일 경로 (OSCAR에서 앵커 포인트로 사용)
        """
        self.features_dir = features_dir
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.max_regions = max_regions
        self.split = split
        self.feature_loader = BottomUpFeaturesLoader(features_dir, max_regions)

        # 어노테이션 로드 (Karpathy split)
        with open(ann_file, "r") as f:
            data = json.load(f)

        # 분할에 따라 데이터 필터링
        self.annotations = []
        split_map = {"train": "train", "val": "val", "test": "test"}
        target_split = split_map.get(split, split)

        if "images" in data:
            # Karpathy split 형식
            for img_info in data["images"]:
                if img_info.get("split", "train") == target_split:
                    image_id = img_info["cocoid"] if "cocoid" in img_info else img_info.get("id", img_info.get("imgid"))
                    for sent in img_info.get("sentences", []):
                        self.annotations.append({
                            "image_id": image_id,
                            "caption": sent["raw"] if "raw" in sent else sent.get("tokens", ""),
                            "filename": img_info.get("filename", f"{image_id}.jpg")
                        })
        elif "annotations" in data:
            # 표준 COCO 형식
            for ann in data["annotations"]:
                self.annotations.append({
                    "image_id": ann["image_id"],
                    "caption": ann["caption"],
                })

        # 객체 태그 로드 (OSCAR의 핵심 요소)
        self.object_tags = {}
        if object_tags_file and os.path.exists(object_tags_file):
            with open(object_tags_file, "r") as f:
                self.object_tags = json.load(f)

        print(f"[데이터] COCO Captions {split} 세트: {len(self.annotations)}개 샘플 로드 완료")

    def __len__(self):
        return len(self.annotations)

    def _get_object_tags(self, image_id):
        """
        이미지에 대한 객체 태그를 반환
        OSCAR에서 텍스트-이미지 정렬의 앵커 포인트로 사용
        """
        tags = self.object_tags.get(str(image_id), [])
        if isinstance(tags, list):
            return " ".join(tags[:20])  # 최대 20개 태그 사용
        return tags if isinstance(tags, str) else ""

    def __getitem__(self, idx):
        ann = self.annotations[idx]
        image_id = ann["image_id"]
        caption = ann["caption"]

        # 객체 태그 가져오기 (OSCAR 입력 형식)
        object_tags = self._get_object_tags(image_id)

        # 텍스트 토큰화: [CLS] caption [SEP] object_tags [SEP]
        if object_tags:
            encoding = self.tokenizer(
                caption, object_tags,
                max_length=self.max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
        else:
            encoding = self.tokenizer(
                caption,
                max_length=self.max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        token_type_ids = encoding.get("token_type_ids", torch.zeros_like(input_ids)).squeeze(0)

        # 시각적 특징 로드
        visual_data = self.feature_loader.load_features(image_id)

        # MLM(Masked Language Modeling) 레이블 생성 (학습 시)
        labels = input_ids.clone()
        # [PAD] 토큰은 손실 계산에서 제외
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "visual_feats": visual_data["visual_feats"],
            "visual_attention_mask": torch.ones(self.max_regions, dtype=torch.long),
            "labels": labels,
            "image_id": image_id,
        }


class VQADataset(Dataset):
    """
    VQA 2.0 데이터셋
    논문에서 시각적 질의응답 태스크에 사용
    """

    def __init__(self, questions_file, annotations_file, features_dir,
                 tokenizer, max_seq_len=70, max_regions=36, split="train",
                 object_tags_file=None, answer_vocab_file=None):
        """
        Args:
            questions_file: VQA 질문 파일 경로
            annotations_file: VQA 어노테이션 파일 경로
            features_dir: Bottom-Up 시각적 특징 디렉토리
            tokenizer: BERT 토크나이저
            max_seq_len: 최대 텍스트 시퀀스 길이
            max_regions: 이미지당 최대 영역 수
            split: 데이터 분할
            object_tags_file: 객체 태그 파일 경로
            answer_vocab_file: 정답 어휘 파일 경로
        """
        self.features_dir = features_dir
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.max_regions = max_regions
        self.feature_loader = BottomUpFeaturesLoader(features_dir, max_regions)

        # 질문 로드
        with open(questions_file, "r") as f:
            questions_data = json.load(f)
        questions = {q["question_id"]: q for q in questions_data["questions"]}

        # 정답 어휘 로드 또는 생성
        self.answer_to_idx = {}
        if answer_vocab_file and os.path.exists(answer_vocab_file):
            with open(answer_vocab_file, "r") as f:
                self.answer_to_idx = json.load(f)
        self.num_answers = max(len(self.answer_to_idx), 3129)  # VQA 2.0 기본 정답 수

        # 어노테이션 로드
        self.data = []
        if annotations_file and os.path.exists(annotations_file):
            with open(annotations_file, "r") as f:
                ann_data = json.load(f)

            for ann in ann_data["annotations"]:
                qid = ann["question_id"]
                if qid in questions:
                    q = questions[qid]
                    # 소프트 레이블 생성 (정답별 빈도 기반)
                    answer_counts = {}
                    for a in ann.get("answers", []):
                        ans = a["answer"]
                        answer_counts[ans] = answer_counts.get(ans, 0) + 1

                    self.data.append({
                        "question_id": qid,
                        "image_id": q["image_id"],
                        "question": q["question"],
                        "answers": answer_counts,
                        "multiple_choice_answer": ann.get("multiple_choice_answer", ""),
                    })
        else:
            # 테스트 셋 (정답 없음)
            for qid, q in questions.items():
                self.data.append({
                    "question_id": qid,
                    "image_id": q["image_id"],
                    "question": q["question"],
                    "answers": {},
                    "multiple_choice_answer": "",
                })

        # 객체 태그 로드
        self.object_tags = {}
        if object_tags_file and os.path.exists(object_tags_file):
            with open(object_tags_file, "r") as f:
                self.object_tags = json.load(f)

        print(f"[데이터] VQA 2.0 {split} 세트: {len(self.data)}개 샘플 로드 완료")

    def __len__(self):
        return len(self.data)

    def _get_object_tags(self, image_id):
        """이미지에 대한 객체 태그 반환"""
        tags = self.object_tags.get(str(image_id), [])
        if isinstance(tags, list):
            return " ".join(tags[:20])
        return tags if isinstance(tags, str) else ""

    def _get_answer_label(self, answer_counts):
        """
        VQA 소프트 레이블 생성
        각 정답의 빈도를 기반으로 소프트 스코어 계산
        """
        label = torch.zeros(self.num_answers, dtype=torch.float32)
        for ans, count in answer_counts.items():
            if ans in self.answer_to_idx:
                idx = self.answer_to_idx[ans]
                # VQA 정확도 공식: min(count / 3, 1.0)
                label[idx] = min(count / 3.0, 1.0)
        return label

    def __getitem__(self, idx):
        item = self.data[idx]
        image_id = item["image_id"]
        question = item["question"]

        # 객체 태그 가져오기
        object_tags = self._get_object_tags(image_id)

        # 텍스트 토큰화: [CLS] question [SEP] object_tags [SEP]
        if object_tags:
            encoding = self.tokenizer(
                question, object_tags,
                max_length=self.max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
        else:
            encoding = self.tokenizer(
                question,
                max_length=self.max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        token_type_ids = encoding.get("token_type_ids", torch.zeros_like(input_ids)).squeeze(0)

        # 시각적 특징 로드
        visual_data = self.feature_loader.load_features(image_id)

        # 정답 레이블
        answer_label = self._get_answer_label(item["answers"])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "visual_feats": visual_data["visual_feats"],
            "visual_attention_mask": torch.ones(self.max_regions, dtype=torch.long),
            "labels": answer_label,
            "question_id": item["question_id"],
            "image_id": image_id,
        }


def build_answer_vocab(annotations_file, output_file, min_count=9):
    """
    VQA 정답 어휘 생성
    최소 출현 횟수 이상인 정답만 포함 (기본 min_count=9 → 약 3,129개 정답)
    """
    with open(annotations_file, "r") as f:
        ann_data = json.load(f)

    answer_counts = {}
    for ann in ann_data["annotations"]:
        for a in ann["answers"]:
            ans = a["answer"]
            answer_counts[ans] = answer_counts.get(ans, 0) + 1

    # 빈도 기준으로 필터링 및 정렬
    vocab = {}
    idx = 0
    for ans, count in sorted(answer_counts.items(), key=lambda x: -x[1]):
        if count >= min_count:
            vocab[ans] = idx
            idx += 1

    with open(output_file, "w") as f:
        json.dump(vocab, f)

    print(f"[데이터] 정답 어휘 생성 완료: {len(vocab)}개 정답 (최소 출현 횟수: {min_count})")
    return vocab


def create_dataloader(dataset, batch_size, shuffle=True, num_workers=4):
    """
    DataLoader 생성 유틸리티 함수
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(shuffle),  # 학습 시에만 마지막 불완전 배치 제거
    )


def get_tokenizer(model_name="bert-base-uncased"):
    """
    BERT 토크나이저 로드
    OSCAR는 BERT 토크나이저를 사용
    """
    tokenizer = BertTokenizer.from_pretrained(model_name)
    return tokenizer


def download_coco_karpathy(data_dir):
    """
    COCO Karpathy split 데이터 다운로드 안내 메시지 출력
    실제 다운로드는 사용자가 수동으로 수행해야 함
    """
    print("=" * 60)
    print("[데이터 다운로드 안내] COCO Captions (Karpathy Split)")
    print("=" * 60)
    print(f"데이터 저장 경로: {data_dir}")
    print()
    print("1. Karpathy split JSON 다운로드:")
    print("   https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip")
    print()
    print("2. Bottom-Up Attention 시각적 특징 다운로드:")
    print("   https://github.com/peteanderson80/bottom-up-attention")
    print("   또는 사전 추출된 특징:")
    print("   https://github.com/microsoft/Oscar (OSCAR 공식 저장소)")
    print()
    print("3. 객체 태그 (OSCAR용):")
    print("   OSCAR 저장소에서 제공하는 객체 태그 파일을 다운로드하세요.")
    print()
    print("디렉토리 구조:")
    print(f"  {data_dir}/")
    print("  ├── dataset_coco.json          (Karpathy split)")
    print("  ├── features/                  (Bottom-Up 특징)")
    print("  │   ├── <image_id>.npy")
    print("  │   └── ...")
    print("  ├── object_tags.json           (OSCAR 객체 태그)")
    print("  └── answer_vocab.json          (VQA 정답 어휘)")
    print("=" * 60)


def download_vqa(data_dir):
    """
    VQA 2.0 데이터 다운로드 안내 메시지 출력
    """
    print("=" * 60)
    print("[데이터 다운로드 안내] VQA 2.0")
    print("=" * 60)
    print(f"데이터 저장 경로: {data_dir}")
    print()
    print("1. VQA 2.0 질문 및 어노테이션 다운로드:")
    print("   https://visualqa.org/download.html")
    print()
    print("2. 필요한 파일:")
    print("   - v2_OpenEnded_mscoco_train2014_questions.json")
    print("   - v2_OpenEnded_mscoco_val2014_questions.json")
    print("   - v2_mscoco_train2014_annotations.json")
    print("   - v2_mscoco_val2014_annotations.json")
    print()
    print("디렉토리 구조:")
    print(f"  {data_dir}/")
    print("  ├── v2_OpenEnded_mscoco_train2014_questions.json")
    print("  ├── v2_mscoco_train2014_annotations.json")
    print("  ├── features/                  (Bottom-Up 특징, COCO와 공유)")
    print("  └── object_tags.json           (OSCAR 객체 태그)")
    print("=" * 60)
