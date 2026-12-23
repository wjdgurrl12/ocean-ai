# ocean-ai

해양 데이터 AI 수업(2026) 실습 저장소. 사용자는 학생이며 한국어로 답한다.

## 구조

```
.
├── CLAUDE.md
├── .gitignore
├── dashboard/
│   ├── build.py             day02 자료 → dashboard.html (CSV 대조 검산 포함)
│   ├── build_report.py      day02 sst_report.html → report.html
│   └── template.html        두 스크립트가 쓰는 틀
├── docs/                    GitHub Pages (https://wjdgurrl12.github.io/ocean-ai/)
│   ├── index.html           부산 바다 수온 브리핑
│   └── sst_report_map.html  day02 보고서 (지도 고정)
└── labs/
    ├── day01/               수온 25°C 이상인 날 찾기, GPU 첫 사용
    │   ├── nb00_first_gpu.ipynb
    │   ├── nb01_warm_days.ipynb
    │   └── busan_sst_week.csv, busan_sst_20240724.csv
    ├── day02/               수온 격자와 두 지점 비교
    │   ├── nb01_grid.ipynb
    │   ├── my_sst.ipynb     과제 제출 노트북
    │   ├── busan_2020_2024.nc, busan_sst_grids.csv
    │   ├── README.md, report_images/
    │   └── sst_report.html, sst_report_map.html, *.png
    └── day03/               수중 사진(SUIM) 픽셀 집계와 CPU·GPU 시간 측정
        ├── nb01_day03.ipynb
        ├── counts_pc.csv, timing_pc.csv   (서버 결과는 *_server.csv)
        ├── hidden_fish/     숨은 물고기 찾기: 사람·AI 대결 게임 (README.md)
        ├── fish_school/     물고기 떼 계산·속도 측정 (서버 실행법은 SERVER.md)
        ├── healing_coral/   회복하는 산호(NCA) 학습 (README.md, SERVER.md)
        └── SUIM.zip         git에 없음. 컴퓨터마다 따로 복사
```

- `dashboard/dashboard.html`, `dashboard/report.html`은 스크립트 출력물이라 git에 없다.
- day02 자료: OISST v2.1 일평균, 부산 주변 12×12 격자(0.25°), 2020–2024.

## 새 차시를 추가할 때

- `labs/dayNN/`에 노트북, 작은 자료, 결과를 함께 둔다. 노트북은 같은 폴더의 상대 경로로 자료를 읽는다.
- 큰 파일(100MB 이상)과 수업 사진은 `.gitignore`에 넣는다.
- 위 구조도에 한 줄을 추가한다.

## 실행 환경

- PC: 저장소 루트는 `C:\ocean-ai\work`, 파이썬은 `C:\ocean-ai\.venv` (3.11).
- GPU 서버: 저장소 루트는 clone한 `ocean-ai` 폴더.

## 작업 규칙

- 노트북은 사용자가 편집기에서 직접 고친다. 열려 있는 `.ipynb`를 디스크에서 바꾸면 편집기 저장에 덮어써지므로, 코드는 붙여 넣을 수 있게 답변으로 준다.
- 그래프에 한글을 쓸 때는 `Malgun Gothic`(Windows)과 `axes.unicode_minus=False`를 설정한다. 제목에는 `−` 대신 `-`를 쓴다.
- 계산 결과는 검산 값과 함께 제시한다.
- commit과 push는 요청받았을 때만 한다. 예외는 아래 "하루 마무리"다.

## 하루 마무리 (매일 18시)
/loop 매일 18시에 CLAUDE.md의 "하루 마무리"를 실행해

18시가 지난 뒤 작업 중이거나 사용자가 "마무리"라고 하면 다음 순서로 commit과 push를 한다.

1. `git pull`
2. `git status`로 바뀐 파일을 확인한다.
3. 아래 "git (공개 저장소)"의 올리지 않는 항목을 뺀다. `git add .` 대신 파일을 지정한다. 노트북은 출력이 빠지는지 확인한다(`nbstripout`).
4. 그날 작업을 요약한 메시지로 commit하고 push한다.
5. 올린 파일과 뺀 파일을 알려 준다.

바뀐 것이 없으면 그렇게만 알린다. 충돌이 나거나 올려도 되는지 애매한 파일이 있으면 push하기 전에 묻는다.

## git (공개 저장소)

- 올리지 않는다: 수업 사진(`SUIM.zip`, `SUIM/`), 사진이 담긴 노트북 출력, `scratch.ipynb`, 토큰·비밀번호·서버 접속 정보, 개인 경로가 보이는 출력.
- `git add .`를 쓰기 전에 `git status`를 확인한다. 노트북 출력 제거는 `nbstripout --install`로 설정한다(clone마다 한 번).
- PC와 서버에서 같은 노트북을 동시에 고치지 않는다. 시작 전 `git pull`, 끝난 뒤 `git push`.
- 작성자 이메일은 GitHub noreply 주소를 쓴다.

## 제출

과제 제출은 LMS에 노트북 파일을 올리는 것이며 GitHub push는 제출이 아니다.
