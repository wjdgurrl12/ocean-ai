# ocean-ai

해양 데이터 AI 수업(2026) 실습 저장소. 사용자는 학생이며 한국어로 답한다.

## 구조

| 경로 | 내용 |
|---|---|
| `labs/dayNN/` | 일차별 실습 노트북과 결과 |
| `dashboard/` | 부산 수온 대시보드 (`build.py`, `build_report.py`, `template.html`) |
| `docs/` | GitHub Pages로 공개되는 HTML |

- PC: 저장소 루트는 `C:\ocean-ai\work`, 파이썬은 `C:\ocean-ai\.venv` (3.11).
- GPU 서버: 저장소 루트는 clone한 `ocean-ai` 폴더.

## 작업 규칙

- 노트북은 사용자가 편집기에서 직접 고친다. 열려 있는 `.ipynb`를 디스크에서 바꾸면 편집기 저장에 덮어써지므로, 코드는 붙여 넣을 수 있게 답변으로 준다.
- 그래프에 한글을 쓸 때는 `Malgun Gothic`(Windows)과 `axes.unicode_minus=False`를 설정한다. 제목에는 `−` 대신 `-`를 쓴다.
- 계산 결과는 검산 값과 함께 제시한다.
- commit과 push는 요청받았을 때만 한다.

## git (공개 저장소)

- 올리지 않는다: 수업 사진(`SUIM.zip`, `SUIM/`), 사진이 담긴 노트북 출력, `scratch.ipynb`, 토큰·비밀번호·서버 접속 정보, 개인 경로가 보이는 출력.
- `git add .`를 쓰기 전에 `git status`를 확인한다. 노트북 출력 제거는 `nbstripout --install`로 설정한다(clone마다 한 번).
- PC와 서버에서 같은 노트북을 동시에 고치지 않는다. 시작 전 `git pull`, 끝난 뒤 `git push`.
- 작성자 이메일은 GitHub noreply 주소를 쓴다.

## 제출

과제 제출은 LMS에 노트북 파일을 올리는 것이며 GitHub push는 제출이 아니다.
