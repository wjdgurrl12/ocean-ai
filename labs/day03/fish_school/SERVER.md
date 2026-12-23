# 서버에서 물고기 떼 크게 돌리기 (VS Code)

PC에서는 10만 마리까지 쟀다. 서버에서는 화면 없이 최대 500만 마리까지 재고, 100만 마리 영상을 만든다.

**약속: GPU는 2번 한 장만 쓴다. 0번은 금지다. 2번을 다른 사람이 쓰고 있으면 시작하지 않는다.**
서버 주소와 계정은 이 문서나 저장소 어디에도 적지 않는다.

## 1. 옮길 파일

PC의 `labs/day03/fish_school/`에서 아래 파일만 옮긴다.

| 파일 | 하는 일 |
|---|---|
| `server.py` | 서버에서 실행하는 파일 |
| `school.py`, `render.py`, `sea.py` | 떼 계산, 그리기, 바다 읽기 |
| `check.py`, `bench.py`, `record.py` | 검산, 측정, 영상 |
| `cache/sea.npz` | 무대 사진과 물고기 그림(약 1.5 MB) |

`SUIM.zip`은 필요 없다. `cache/sea.npz`에는 수업 사진이 들어 있으므로 **GitHub를 거치지 말고 직접** 옮긴다.

1. VS Code에서 `F1` → `Remote-SSH: Connect to Host...`로 서버에 연결한다.
2. `파일 → 폴더 열기`로 서버의 작업 폴더를 연다.
3. 왼쪽 탐색기에서 `fish_school` 폴더를 만들고, 그 안에 `cache` 폴더를 만든다.
4. Windows 탐색기에서 위 파일을 끌어다 놓는다. `sea.npz`는 `cache` 안에 넣는다.

이제부터 명령은 VS Code의 **원격 터미널**(`` Ctrl+` ``)에 입력한다.

```bash
cd fish_school
ls . cache
```

## 2. 파이썬 환경 확인

```bash
python3 -c "import sys, torch, numpy, PIL; print(sys.version); print(torch.__version__, torch.version.cuda)"
```

- 버전이 나오면 그대로 쓴다. 파이썬은 3.9 이상이어야 한다.
- `No module named ...`가 나오면 수업에서 쓰던 가상환경이나 conda 환경을 먼저 켜고 다시 해 본다.
- 그래도 없으면 **마음대로 설치하지 말고** 어떤 환경을 써야 하는지 먼저 확인한다.
- `scipy`, `matplotlib`, `tkinter`는 서버에 없어도 된다.

## 3. GPU 2번이 비었는지 확인

```bash
nvidia-smi
```

2번 줄의 메모리가 거의 0이고 사용률이 0%에 가까우면 비어 있는 것이다. 누가 쓰고 있으면 여기서 멈춘다.
`server.py`도 시작할 때 다시 검사해서, 번호가 1·2·3 중 하나가 아니거나, 2번이 사용 중이거나, 빈 메모리가 12 GiB보다 적으면 스스로 멈춘다.

## 4. 짧은 시험

```bash
CUDA_VISIBLE_DEVICES=2 python3 server.py quick
```

이웃 계산 검산이 `[통과]`로 나오고 `모두 끝났습니다.`가 보이면 된다.

## 5. 큰 측정과 영상

연결이 끊겨도 계속되게 실행한다. 먼저 `tmux`가 있는지 본다.

```bash
command -v tmux
```

### 경로가 나오면: tmux

```bash
tmux new -s fish
```

새로 열린 화면에서 실행한다.

```bash
CUDA_VISIBLE_DEVICES=2 python3 -u server.py 2>&1 | tee fish.log
```

- 화면만 빠져나오기: `Ctrl+B`를 누르고 뗀 다음 `D`. 실행은 계속된다.
- 다시 들어가기: `tmux attach -t fish`
- 멈추기: 다시 들어가서 `Ctrl+C`

### 아무것도 안 나오면: nohup

```bash
CUDA_VISIBLE_DEVICES=2 nohup python3 -u server.py > fish.log 2>&1 &
echo $! > fish.pid
```

- 진행 보기: `tail -f fish.log` (보기만 그만두려면 `Ctrl+C`)
- 멈추기: `kill $(cat fish.pid)`

순서는 검산 → GPU 측정 → 영상 → CPU 측정이다. 한 줄 잴 때마다 CSV에 저장하므로 중간에 멈춰도 잰 것은 남는다.

### 한 부분만 다시 하기

```bash
CUDA_VISIBLE_DEVICES=2 python3 server.py gpu
CUDA_VISIBLE_DEVICES=2 python3 server.py video
CUDA_VISIBLE_DEVICES=2 python3 server.py cpu
```

**산호 학습이 3번에서 함께 돌면 CPU 측정이 느려질 수 있다.** 최종 CPU 값은 산호 학습이 끝난 뒤 `cpu`만 다시 재는 것이 좋다.
CSV의 `cpu_busy`(측정 직전 CPU 사용률 %), `other_gpus`(측정 직전 다른 GPU의 번호:사용률), `gpus_at_start`(시작 전 모든 GPU)에 다른 작업이 있었는지 남는다. `other_gpus`에 `3:90`처럼 나오면 산호 학습이 함께 돌고 있던 것이다.
공용 서버라 CPU는 최대 16스레드만 쓰고, 그 수를 `threads`에 적는다.

## 6. PC로 가져올 파일

VS Code 탐색기에서 오른쪽 클릭 → `Download...`로 PC의 `fish_school` 폴더에 받는다.

- `timing_server_gpu.csv`, `timing_server_cpu.csv`
- `fish_school_server.gif`, 있으면 `fish_school_server.mp4` (사진이 들어 있어 GitHub에 올리지 않는다)
- `fish.log` (개인 경로가 들어 있을 수 있어 GitHub에 올리지 않는다)

PC에서 그래프를 그린다. PowerShell에서 `labs\day03\fish_school` 폴더로 가서 실행한다.

```powershell
C:\ocean-ai\.venv\Scripts\python.exe plot.py server
```

이 명령은 PC와 서버의 식별값도 비교한다.

- `start_id`: 장애물, 마릿수, 처음 위치가 같은지
- `rule_id`: 계산식 파일 `school.py`가 같은지

다르다고 나오면 옮긴 파일이 서로 다른 것이므로 속도를 비교하지 않는다.
