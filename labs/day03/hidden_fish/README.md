# 숨은 물고기 찾기: 숨기는 AI, 찾는 AI, 그리고 나

수중 사진 속 숨은 물고기를 사람과 AI가 찾는 게임에서 시작해, AI가 그린 만화풍 바다의 숨은그림찾기로 바꿔 간 프로젝트다.

**바로 보기:** https://wjdgurrl12.github.io/ocean-ai/hidden_fish/
(설명 화면과 결과 화면에는 물고기 위치가 나오므로 게임을 먼저 한다.)

## 진행 순서

1. SUIM 사진 1,598쌍에서 주변과 비슷한 물고기 사진 20장을 골라 사진 게임을 만들었다.
2. DeepLabV3-ResNet50을 서버 GPU 한 장으로 20에폭 학습해 물고기 영역을 찾게 했다.
3. SUIM 정답 그림의 산호·바위 **배치만** 빌려, SDXL이 만화풍 바다 10장을 새로 그렸다(서버 GPU).
4. 첫 물고기는 바로 보여서, 산호 뒤에 가리고 배경색에 맞춰 작게 그리는 코드를 만들었다(PC).
5. 같은 AI에게 만화 그림을 풀게 했다.

## 결과

| 항목 | 값 |
|---|---|
| 시험 IoU, 비슷한 장면을 뺀 80장 | 0.724 |
| 시험 IoU, 전체 110장 | 0.771 |
| 사진 게임 (한 장에 한 번 클릭) | 18장 중 15장 (2장은 확신이 낮아 운에 가깝다) |
| 만화 그림, 첫 시험 / 최종 | 10장 중 2장 / **0장** |

검산: 시험 점수는 `test_score.json`, 에폭별 기록은 `train_log.csv`, 사진 게임의 AI 답은 `ai_points.csv`에 있다.

## 한계

- 시간이 부족해 **사진을 애니메이션으로 바꿔 다시 학습시키지 못했다.** 찾는 AI는 실제 사진만 배웠으므로, 0장은 만화를 배우지 않은 AI의 결과다. 그림체 때문인지 잘 숨겨서인지는 나누지 못했다.
- 사람의 실제 기록은 아직 없다. 공개한 결과 화면은 **사람 기록이 가짜**이고 AI 결과만 실제다.
- 난이도 상·중·하는 그림에서 잰 값과 눈으로 본 **예비 확인**까지만 했다.
- 서버 GPU는 함께 쓰므로, 걸린 시간은 순수 성능 측정이 아니다.

## 코드

| 파일 | 하는 일 |
|---|---|
| `find_hidden.py` | 숨은 물고기 사진 고르기 (`scores.csv`) |
| `make_split.py` | 학습·검증·시험 나누기 (`split.json`) |
| `train_fish.py` | 물고기 찾는 AI 학습 |
| `build_game.py` + `game_template.html` | 사진 게임. 수업 사진이 들어가므로 만든 파일은 올리지 않는다 |
| `art_trial.py` | 만화풍 바다와 첫 시험용 물고기 (서버 GPU) |
| `art_hide.py` | 산호 뒤에 물고기 숨기기 (PC) |
| `art_levels.py` | 상·중·하 30장을 만들고 재기 |
| `art_solve.py` | 학습한 AI가 만화 그림 풀기 |
| `build_art_game.py` + `art_game_template.html` | 만화 게임 |
| `build_result.py` + `result_template.html` | 사람과 AI 결과 비교 화면 |
| `build_gpu_story.py` + `gpu_story_template.html` | GPU와 그림 활용 설명 화면 |

## 다시 만들기

수업 사진(`../SUIM.zip`), 학습한 모델(`fish_model.pt`), 그림 폴더(`art_*/`)는 저장소에 없다.

```bash
python find_hidden.py
python make_split.py
CUDA_VISIBLE_DEVICES=번호 python train_fish.py      # 서버
CUDA_VISIBLE_DEVICES=번호 python art_trial.py       # 서버, diffusers 필요
python art_hide.py --dry --reuse art_trial --seed 4 --out art_v3
python art_solve.py --art art_v3
python build_art_game.py --art art_v3
python build_gpu_story.py
python build_result.py 기록.csv
```

서버에서는 시작 전에 `nvidia-smi`로 확인하고 비어 있는 GPU 한 장만 쓴다.

참가자 기록 CSV와 `_result.html`에는 이름이 들어 있으므로 올리지 않는다.
