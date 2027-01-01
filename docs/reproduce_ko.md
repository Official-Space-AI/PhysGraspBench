# 한국어 재현 안내: PG-T2 학습부터 결과 파일까지

**기준은 [README.md](../README.md)입니다.** 이 문서는 README의 "Train a policy and score it"을 한국어로 옮긴 것이고, 명령은 그대로 가져왔습니다.
두 문서가 다르면 README를 따르십시오.

정해진 힘을 넘기지 않고 두부를 집어 옮기는 과제 PG-T2 하나를 처음부터 끝까지 돌립니다. 공개 모델 [SmolVLA](https://huggingface.co/lerobot/smolvla_base)를
시연 데이터로 파인튜닝하고, 평가용 에피소드 360개에서 평가한 다음, 제출할 수 있는 결과 파일을 만듭니다.

## 0. 준비물

- Linux, 또는 WSL2를 쓰는 Windows
- NVIDIA GPU. 물리 시뮬레이션이 CUDA에서 돌기 때문에 꼭 필요합니다.
- [uv](https://docs.astral.sh/uv/)

단계별 GPU 메모리와 걸리는 시간, 디스크 용량은 README의 [What you need](../README.md#what-you-need)에 있습니다. GPU 메모리가 작으면 이 절을 먼저 보고
배치 크기를 정하세요.

## 1. 설치

```bash
git clone https://github.com/Official-Space-AI/PhysGraspBench.git
cd PhysGraspBench
```

학습에 쓰는 패키지까지 한 번에 설치합니다.

```bash
uv sync --frozen --python 3.12 --extra sim --extra records --extra data --extra smolvla
source .venv/bin/activate
python -m spaceai_benchmark.gpu       # the name of your GPU
export SPACEAI_BENCH_COMMIT=$(git rev-parse HEAD)     # the records say which code made them
```

세 번째 명령이 GPU 이름을 출력하면 준비가 끝난 것입니다. GPU를 찾지 못하면 무엇을 확인해야 하는지 한 줄로 알려 줍니다. 이 상태에서는 시뮬레이션이
돌지 않습니다. 마지막 줄의 환경 변수는 어느 코드로 평가했는지 기록에 남기는 값입니다. 터미널을 새로 열면 `source`와 `export`를 다시 실행하세요.

## 2. 데이터 받기

PG-T2의 시연 400개(38.9 GB)와 평가용 시작 상태(0.2 GB)를 받습니다.

```bash
python -m spaceai_benchmark.download --list
python -m spaceai_benchmark.download pg-t2-demos frozen-tofu
```

- 데이터는 Hugging Face의 [Official-Space-AI/PhysGraspBench](https://huggingface.co/datasets/Official-Space-AI/PhysGraspBench)에 있습니다.
  라이선스는 CC BY 4.0입니다.
- 받은 파일의 크기, sha256, 행 수를 확인한 다음에 `data/`에 넣습니다. 이미 있는 파일은 덮어쓰지 않습니다.
- 로그인하지 않으면 Hugging Face가 5분 동안 받는 요청 수에 한도가 있습니다. `frozen-tofu`는 작은 파일 1,542개라 이 한도에 닿을 수 있습니다. "Rate limited"라고 나와도
  기다렸다가 저절로 이어서 받습니다. `hf auth login`으로 로그인하면 한도가 높아집니다.
- 받아 둔 사본이 있으면 `--from FOLDER`로 거기서 가져올 수 있습니다. `FOLDER`는 사본의 `index.json`이 들어 있는 폴더입니다.

## 3. 학습

시연 데이터가 LeRobot 데이터셋 형식이라 LeRobot의 정책은 무엇이든 학습할 수 있습니다. 평가는 관측을 한 번에 하나씩 읽고 최대 16스텝을 예측하는 정책(SmolVLA, ACT 등)을
지원합니다. 여기서는 SmolVLA를 씁니다. `lerobot-train`을 그대로 쓰면 액션이
숫자 하나(그리퍼 폭)인 두부 과제에서 크기 오류로 멈춥니다. 아래 첫 줄은 그 부분만 고쳐서 같은 프로그램을 실행하는 명령이고, 옵션은 모두 같습니다.

```bash
python -m spaceai_benchmark.dp.lerobot_train --policy.path=lerobot/smolvla_base --policy.push_to_hub=false --policy.device=cuda \
  --policy.chunk_size=16 --policy.n_action_steps=8 \
  --dataset.repo_id=local/pgt2_demos_touch --dataset.root=data/pgt2_demos_touch \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --batch_size=32 --steps=5000 --save_freq=5000 --num_workers=8 --seed=0 \
  --output_dir=outputs/smolvla --job_name=smolvla
```

- `--rename_map`: SmolVLA는 카메라를 번호로 부르기 때문에 이름을 바꿔 줍니다.
- `--policy.chunk_size`: 한 번에 예측하는 액션 수입니다. 16을 넘을 수 없습니다.
- `--policy.n_action_steps`: 예측한 액션 중 몇 개를 실행하고 다시 관측할지 정합니다.
- `--batch_size`: GPU 메모리에 맞춰 줄이세요.

5,000스텝은 전체 과정을 확인하기 위한 짧은 학습입니다. 점수를 내려면 더 길게 학습하세요.

## 4. 평가

체크포인트를 평가용 에피소드 360개에서 평가합니다. 시작 상태는 240개이고, 그중 120개는 힘 한계를 그대로 줄 때와 절반만 줄 때 두 번 돌립니다. GPU 한 장에서
30개씩 동시에 돌리며, RTX 5090 한 장으로 70분쯤 걸립니다. 시간을 잰 조건은 README의 [What you need](../README.md#what-you-need)에 있습니다.

```bash
export SPACEAI_POLICY=outputs/smolvla/checkpoints/last/pretrained_model SPACEAI_POLICY_NAME=smolvla
python run_benchmark.py --task PG-T2 --policy spaceai_benchmark.runner.lerobot_policy:from_env \
  --limits limits/limits_20261224_press.json --out runs/pg-t2/smolvla/seed-0
```

- 먼저 하나만 돌려 보려면 `--rows pg-t2-train-000`을 붙이세요. 결과 파일에는 360개가 모두 필요합니다.
- 중간에 멈췄으면 같은 명령을 다시 실행하세요. 끝난 에피소드는 건너뛰고 남은 것만 돌립니다.
- GPU 메모리가 작으면 `--together 10`처럼 동시에 돌리는 수를 줄이고, GPU가 두 장이면 `--gpus 0,1`로 나누세요.

## 5. 결과 파일 만들기

모델 카드를 먼저 만들고, 그다음 결과 파일을 만듭니다. 모델 카드에는 어떤 모델이고 무엇으로 학습했는지가 들어갑니다. 결과 파일을 만들 때는 기록을 다시
채점하고 내용을 모두 검사합니다.

```bash
python -m spaceai_benchmark.lerobot_card --runs runs/pg-t2/smolvla/seed-0 --train outputs/smolvla --data data/pgt2_demos_touch \
  --weights lerobot/smolvla_base https://huggingface.co/lerobot/smolvla_base --repo https://github.com/YOU/YOUR-CODE \
  --commit YOUR_COMMIT --hours 0.3 --seeds-trained 1 --out runs/pg-t2/smolvla.json
python -m spaceai_benchmark.aggregate --task PG-T2 --runs runs/pg-t2 --cards runs/pg-t2/smolvla.json \
  --limits limits/limits_20261224_press.json --out runs/results_pg-t2.json
```

아래 네 가지는 자신의 값으로 바꿔야 합니다.

| 옵션 | 넣을 값 |
|---|---|
| `--repo` | 학습 코드가 있는 저장소 주소 |
| `--commit` | 학습에 쓴 그 코드의 커밋. 이 벤치마크의 커밋이 아닙니다 |
| `--hours` | 학습에 걸린 시간, 시간 단위 |
| `--seeds-trained` | 학습한 시드 수. 결과를 내지 않은 시드도 셉니다 |

결과는 `runs/results_pg-t2.json`에 저장됩니다. 같은 에피소드로 채점하는 PG-T1의 점수도 이 파일에 함께 들어갑니다. 결과 파일이 어떻게 생겼는지는 저희 베이스라인의
[`results_pg-t2.json`](evidence/tofu_dp_h200_20261229/results_pg-t2.json)에서 볼 수 있습니다.

## 다음에 볼 것

- **학습 없이 첫 점수부터 보기:** README의 [A first score, without training](../README.md#a-first-score-without-training)에 명령이 있습니다. 시연 데이터도 학습용 패키지도
  필요 없습니다.
- **PG-T3:** 순서는 같고 이름만 일부 달라집니다. README의 [PG-T3](../README.md#pg-t3)에 표로 있습니다.
- **데이터에 있는 다른 과제:** 딸기 포장, 커넥터 꽂기와 빼기, 케이블을 클립에 끼우기의 시연이 미리 보기로 들어 있습니다. 실행하고 채점하는
  코드는 이번 버전에 없습니다. README의 [More demonstrations in the data](../README.md#more-demonstrations-in-the-data)를 보세요.
- **직접 만든 정책:** [your_policy.md](your_policy.md)에 정책이 읽는 값과 내보내는 값이 단위와 함께 있습니다.
- **결과 제출:** README의 [Submit a result](../README.md#submit-a-result)를 따르세요. 체크포인트는 평가 전에 정하고, 평가 결과를 보고 고르면 안 됩니다. 평가는 한 번만
  돌립니다.
- **채점 규칙:** 전체 규칙은 [eval_protocol.md](eval_protocol.md)에, PG-T2의 규칙은 [pgb_t2.md](pgb_t2.md)에 있습니다.
- **벤치마크의 범위:** 1.0 버전이 다루는 것과 점수를 읽고 비교하는 방법은 [scope.md](scope.md)에 있습니다.
