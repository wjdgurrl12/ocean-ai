# 서버에서 산호를 크게 학습하기 (VS Code)

PC에서는 짧은 시험과 화면 실행만 한다. 긴 학습은 서버에서 한다.

**약속: GPU는 3번 한 장만 쓴다. 0번은 금지다. 3번을 다른 사람이 쓰고 있으면 시작하지 않는다.**
서버 주소와 계정은 이 문서나 저장소 어디에도 적지 않는다.

## 1. 옮길 파일

PC의 `labs/day03/healing_coral/`에서 아래 파일만 옮긴다.

| 파일 | 하는 일 |
|---|---|
| `nca.py` | 세포 규칙, 크기 설정, GPU 검사 |
| `train.py` | 학습 |
| `bench.py` | CPU·GPU 속도 측정 |
| `targets/target_fan_96.png` | 큰 학습의 목표 그림 |
| `targets/target_soft_96.png` | 예비 산호(연산호)의 목표 그림 |
| `targets/target_fan_24.png` | 짧은 시험의 목표 그림 |

`SUIM.zip`은 필요 없다. 목표 그림은 수업 사진에서 오린 것이므로 **GitHub를 거치지 말고 직접** 옮긴다.

1. VS Code에서 `F1` → `Remote-SSH: Connect to Host...`로 서버에 연결한다.
2. `파일 → 폴더 열기`로 서버의 작업 폴더를 연다.
3. 왼쪽 탐색기에서 `healing_coral` 폴더를 만들고, 그 안에 `targets` 폴더를 만든다.
4. Windows 탐색기에서 위 파일을 끌어다 놓는다. 그림 세 장은 `targets` 안에 넣는다.

이제부터 명령은 VS Code의 **원격 터미널**(`` Ctrl+` ``)에 입력한다.

```bash
cd healing_coral
ls . targets
```

## 2. 파이썬 환경 확인

```bash
python3 -c "import sys, torch, numpy, PIL; print(sys.version); print(torch.__version__, torch.version.cuda)"
```

- 버전이 나오면 그대로 쓴다. 파이썬은 3.9 이상, torch는 2.1 이상이어야 한다.
- `No module named ...`가 나오면 수업에서 쓰던 가상환경이나 conda 환경을 먼저 켜고 다시 해 본다.
- 그래도 없으면 **마음대로 설치하지 말고** 어떤 환경을 써야 하는지 먼저 확인한다.
- `matplotlib`은 속도 그래프를 그릴 때만 필요하다. 없어도 CSV는 저장된다.

## 3. GPU 3번이 비었는지 확인

```bash
nvidia-smi
```

3번 줄의 메모리가 거의 0이고 사용률이 0%에 가까우면 비어 있는 것이다. **누가 쓰고 있으면 여기서 멈춘다.**
`train.py`도 시작할 때 다시 검사한다. 번호가 1·2·3 중 하나가 아니거나, GPU가 1장만 보이지 않거나, 이미 2GB 넘게 쓰고 있거나, 빈 메모리가 24GB보다 적으면 스스로 멈춘다.

## 4. 짧은 시험

아주 작은 설정으로 끝까지 도는지 본다.

```bash
CUDA_VISIBLE_DEVICES=3 python3 train.py --preset tiny --run test
```

`전체 완료`가 나오면 큰 설정의 시간과 메모리를 잰다. 이 명령은 아무것도 저장하지 않는다.

```bash
CUDA_VISIBLE_DEVICES=3 python3 train.py --preset big --probe
```

`전체 36000회 예상 시간`과 `GPU 최고 메모리`가 나온다. 이 값을 보고 5번으로 넘어간다.

### 큰 설정(`big`)

| | PC 첫 시험 `small` | 서버 설정 `big` |
|---|---|---|
| 산호 | 가지 산호 | 붉은 부채산호(색 보정) |
| 격자 | 64x64 (산호 48칸) | 128x128 (산호 96칸) |
| 칸마다 가진 숫자 | 16 | 32 |
| 규칙의 파라미터 | 8,320 | 33,024 |
| 한 번에 키우는 수(배치) | 8 | 8 |
| 학습 1회의 걸음 수 | 64~96 | 160~224 |
| 학습 횟수(자라기/유지/회복) | 1,500 / 2,500 / 6,000 | 4,000 / 8,000 / 24,000 |

- **메모리 추정: 약 13GB.** PC에서 같은 규칙을 배치 2로 잰 값을 비례로 늘린 것이다.
- **시간 추정: 4~8시간.** PC에서 잰 값으로 계산하고 서버 GPU가 10배쯤 빠르다고 가정했다. 많이 틀릴 수 있으니 위의 `--probe` 결과를 믿는다.

크기를 바꾸려면 옵션을 붙이고 `--run`에 새 이름을 준다. 예상보다 오래 걸리면 횟수를 줄인다.

```bash
CUDA_VISIBLE_DEVICES=3 python3 train.py --preset big --run big_short --iters 3000 5000 12000
```

바꿀 수 있는 것: `--size`(산호 크기), `--pad`(여백), `--channels`, `--hidden`, `--batch`, `--pool`, `--steps`, `--iters`, `--segments`. 메모리가 모자라면 `--segments 8`을 쓴다. 결과는 같고 메모리만 줄어든다. `--size`를 바꾸면 PC에서 `make_target.py --size 숫자`로 만든 목표 그림도 옮겨야 한다.

## 5. 큰 학습

VS Code를 닫거나 연결이 끊겨도 계속되게 실행한다. 먼저 `tmux`가 있는지 본다.

```bash
command -v tmux
```

### 경로가 나오면: tmux

```bash
tmux new -s coral
```

새로 열린 화면에서 실행한다. 파이썬 가상환경을 쓴다면 이 화면에서 다시 켠다.

```bash
CUDA_VISIBLE_DEVICES=3 python3 -u train.py --preset big --run big 2>&1 | tee -i -a coral.log
```

- 화면만 빠져나오기: `Ctrl+B`를 누르고 뗀 다음 `D`. 학습은 계속된다.
- 다시 들어가기: `tmux attach -t coral`

### 아무것도 안 나오면: nohup

```bash
CUDA_VISIBLE_DEVICES=3 nohup python3 -u train.py --preset big --run big >> coral.log 2>&1 &
```

### 진행 보기

```bash
tail -n 20 coral.log
```

한 줄에 지금까지 횟수, 단계, 오차, 남은 시간이 나온다. `시험` 줄은 500회마다 자란 뒤·오래 둔 뒤·회복 뒤의 오차다. 낮을수록 좋다.

VS Code 탐색기에서 `runs/big/preview.png`를 누르면 지금 모습이 보인다. 500회마다 바뀐다.
왼쪽부터 **목표, 자란 모습, 상처 직후, 회복 뒤**다. 뒤의 두 그림은 회복 단계(12,000회 이후)부터 의미가 있다.

### 4,000회쯤에서 한 번 판단하기

부채산호는 가지가 가늘어 배우기 어렵다. PC에서 48칸으로 800회 시험했을 때 부채 모양은 자랐지만 **가지 사이의 틈은 뭉개졌다.**

`preview.png`의 두 번째 그림을 본다.

- 가지와 틈이 보이기 시작한다: 계속한다.
- 아직 뭉개진 덩어리다: 12,000회(유지 단계 끝)까지만 더 본다. 그때도 같으면 아래 방법으로 멈추고 예비 산호로 바꾼다.

```bash
CUDA_VISIBLE_DEVICES=3 python3 -u train.py --preset big --coral soft --run big_soft 2>&1 | tee -i -a coral_soft.log
```

자라기 단계(4,000회 전)의 `시험` 숫자는 커도 괜찮다. 아직 배우지 않은 긴 걸음까지 재기 때문이다. 이때는 `grow 오차`가 줄어드는지 본다.

### 안전하게 멈추기

아래 명령은 tmux와 nohup에서 모두 된다. 하던 1회를 마치고 저장한 뒤 멈춘다.

```bash
touch runs/big/STOP
```

`저장하고 멈춤`이 `coral.log`에 나왔는지 확인한다. `kill -9`는 저장하지 못하므로 쓰지 않는다.

### 이어서 하기

3번이 비었는지 다시 확인하고, 5번의 **같은 명령을 그대로** 실행한다. 저장한 곳부터 이어 간다. 갑자기 꺼졌다면 마지막 저장(500회마다)부터 이어 간다.

`멈춤: ... 규칙이 망가졌습니다(NaN)`가 나와도 같은 명령을 다시 실행하면 된다. 같은 곳에서 되풀이되면 거기서 멈추고 `coral.log`를 보여 준다.

## 6. 속도 측정

학습이 끝난 뒤, **물고기 떼(2번)도 돌지 않을 때** 잰다. 둘 다 CPU를 쓰므로 함께 돌면 CPU 값이 느려진다.

```bash
CUDA_VISIBLE_DEVICES=3 python3 bench.py
```

PC와 같은 작은 작업을 재고 `timing_server.csv`에 같은 형식으로 남긴다. 공용 서버라 CPU는 8스레드만 쓰고, 그 수를 `cpu_threads`에 적는다.

## 7. PC로 가져올 파일

VS Code 탐색기에서 오른쪽 클릭 → `Download...`로 받는다.

| 서버 파일 | PC에서 넣을 곳 |
|---|---|
| `runs/big/config.json` | `healing_coral/runs/big/` |
| `runs/big/model_grow.pt`, `model_persist.pt`, `model_heal.pt`, `best_heal.pt` | `healing_coral/runs/big/` |
| `runs/big/train_log.csv`, `val_log.csv` | `healing_coral/runs/big/` |
| `timing_server.csv`, 있으면 `timing_server.png` | `healing_coral/` |

`checkpoint.pt`(수백 MB)는 이어서 학습할 때만 필요하므로 서버에 둔다.
가중치에는 산호 그림이 담긴 셈이고 `coral.log`에는 개인 경로가 들어갈 수 있다. 둘 다 GitHub에 올리지 않는다.

## 8. PC에서 결과 만들기

PowerShell에서 `labs\day03\healing_coral` 폴더로 가서 실행한다.

```powershell
C:\ocean-ai\.venv\Scripts\python.exe evaluate.py --run big
```

```powershell
C:\ocean-ai\.venv\Scripts\python.exe build_html.py --run big
```

`runs/big/`에 회복 오차표, 그래프, GIF, `coral.html`이 생긴다.
