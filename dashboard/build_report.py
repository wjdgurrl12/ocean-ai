"""2일차 보고서(sst_report.html)를 '요약 브리핑' 디자인으로 다시 만든다.

글과 표는 원본을 그대로 쓰고, 그림은 NetCDF에서 다시 계산해 SVG로 그린다.
계산한 값이 원본 표의 값과 다르면 알려 준다.

실행: C:\\ocean-ai\\.venv\\Scripts\\python.exe C:\\ocean-ai\\work\\dashboard\\build_report.py
"""
import json
import re
from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "labs" / "day02"

with xr.open_dataset(DATA / "busan_2020_2024.nc", engine="scipy") as ds:
    sst = ds["sst"].load()
source = (DATA / "sst_report.html").read_text(encoding="utf-8")

# 고립된 칸(33.125N, 130.375E)과 값이 없는 칸은 지도 분석에서 뺀다.
ocean = sst.where((sst.count("time") > 0) & ~((sst.lat == 33.125) & (sst.lon == 130.375)))
LAT = [float(v) for v in sst.lat.values]
LON = [float(v) for v in sst.lon.values]
YEARS = list(range(2020, 2025))

W, E = (34.625, 128.125), (34.625, 130.625)
SW, NE = (33.125, 128.125), (35.875, 130.875)
BUSAN, FAR = (35.125, 129.125), (35.125, 130.625)


def month_by_year(month):
    return ocean.where(sst.time.dt.month == month, drop=True).groupby("time.year").mean("time")


def cell(field, point):
    return field.sel(lat=point[0], lon=point[1]).values


def pair(a, b, month):
    """두 지점 모두 값이 있는 날만 써서 연도별 평균 (a, b)를 낸다."""
    x, y = sst.sel(lat=a[0], lon=a[1]), sst.sel(lat=b[0], lon=b[1])
    keep = x.notnull() & y.notnull()
    if month:
        keep = keep & (sst.time.dt.month == month)
    return tuple(v.where(keep, drop=True).groupby("time.year").mean("time").values for v in (x, y))


aug, feb = month_by_year(8), month_by_year(2)
annual = ocean.groupby("time.year").mean("time")
monthly24 = ocean.sel(time="2024").groupby("time.month").mean("time")


def top_cell(field):
    """부산 앞과 5년 평균 차이의 절댓값이 가장 큰 칸."""
    diff = cell(field, BUSAN).mean() - field.mean("year")
    i, j = np.unravel_index(np.nanargmax(np.abs(diff.values)), diff.shape)
    return (LAT[i], LON[j])


top_aug, top_feb = top_cell(aug), top_cell(feb)

# ---------- 지도 ----------
template = (HERE / "template.html").read_text(encoding="utf-8")
block = template[template.index("const LAND = [") + len("const LAND = "):]
block = block[:block.index("\n];") + 3].rstrip(";")
block = re.sub(r"//.*", "", block)
LAND = json.loads(re.sub(r",\s*\]", "]", block))

MW, MH = 720, 874


def px(lon):
    return (lon - 128) / 3 * MW


def py(lat):
    return (36 - lat) / 3 * MH


LAND_PATH = "".join("M" + "L".join(f"{px(x):.1f} {py(y):.1f}" for x, y in p) + "Z" for p in LAND)
SEQ = ["#ffe9e0", "#ffc4b0", "#ff977d", "#ef6450", "#d13a34", "#a31f27", "#6e0f1f"]
DIV = ["#184f95", "#3987e5", "#9ec5f4", "#eeede9", "#f4a9a8", "#e34948", "#9c2423"]
RED, BLUE = "#c22f31", "#1f66b8"
A, B = "#1d6fd1", "#0c8f72"


def ramp(colors, t):
    t = min(max(float(t), 0), 1) * (len(colors) - 1)
    i = min(int(t), len(colors) - 2)
    a, b = (np.array([int(c[k:k + 2], 16) for k in (1, 3, 5)]) for c in colors[i:i + 2])
    return "#%02x%02x%02x" % tuple(int(v) for v in np.round(a + (b - a) * (t - i)))


def svg_map(values, lo, hi, colors, label, marks=(), small=False):
    """칸 지도. values는 (위도, 경도) 배열, marks는 (지점, 이름, 색) 목록."""
    cw, ch = MW / len(LON), MH / len(LAT)
    out = [f'<svg class="map" viewBox="0 0 {MW} {MH}" role="img" aria-label="{label}">',
           f'<rect width="{MW}" height="{MH}" fill="#dfe9ef"/>']
    for i, la in enumerate(LAT):
        for j, lo_ in enumerate(LON):
            v = values[i, j]
            if np.isnan(v):
                continue
            out.append(f'<rect x="{px(lo_) - cw / 2:.1f}" y="{py(la) - ch / 2:.1f}" width="{cw + .6:.1f}" '
                       f'height="{ch + .6:.1f}" fill="{ramp(colors, (v - lo) / (hi - lo))}">'
                       f'<title>{la}°N, {lo_}°E : {v:.2f}°C</title></rect>')
    out.append(f'<path d="{LAND_PATH}" fill="#e9e4d8" stroke="#8c9aa3" stroke-width="1.2"/>')
    for point, name, color in marks:
        x, y = px(point[1]), py(point[0])
        r = 20 if small else 11
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="#fff" stroke-width="{r / 3:.1f}"/>')
        if name and not small:
            end = x > MW - 160
            out.append(f'<text x="{x + (-18 if end else 18):.1f}" y="{y + 7:.1f}" text-anchor="{"end" if end else "start"}" '
                       f'class="mark">{name}</text>')
    out.append("</svg>")
    return "".join(out)


def legend(colors, lo, hi, note):
    mid = (lo + hi) / 2
    return (f'<div class="legend"><i style="background:linear-gradient(90deg,{",".join(colors)})"></i>'
            f'<div><span>{lo:+.1f}</span><span>{mid:+.1f}</span><span>{hi:+.1f}°C</span></div><p>{note}</p></div>'
            if lo < 0 else
            f'<div class="legend"><i style="background:linear-gradient(90deg,{",".join(colors)})"></i>'
            f'<div><span>{lo:.1f}</span><span>{mid:.1f}</span><span>{hi:.1f}°C</span></div><p>{note}</p></div>')


def diff_panel(diff, marks, note, title):
    m = float(np.nanmax(np.abs(diff)))
    return {"title": title, "html": svg_map(diff, -m, m, DIV, title, marks) + legend(DIV, -m, m, note)}


def diff_from(point, field):
    return (cell(field, point).mean() - field.mean("year")).values


mean_aug = aug.mean("year").values
panels = {
    "pos": {"title": "비교한 지점의 위치 · 8월 평균 수온 (2020~2024)",
            "html": svg_map(mean_aug, float(np.nanmin(mean_aug)), float(np.nanmax(mean_aug)), SEQ, "비교 지점 위치",
                            [(W, "서쪽", A), (E, "동쪽", B), (BUSAN, "부산 앞", "#102a3c"), (FAR, "먼 바다", "#102a3c")])
            + legend(SEQ, float(np.nanmin(mean_aug)), float(np.nanmax(mean_aug)), "붉을수록 따뜻함")},
    "west": diff_panel(diff_from(W, aug), [(W, "기준(서쪽)", "#102a3c"), ((35.375, 129.625), "차이 작음", "#fff"),
                                           ((33.125, 128.125), "차이 큼", "#111")],
                       "파랑: 그 칸이 더 따뜻함 · 빨강: 기준이 더 따뜻함", "서쪽 지점 - 각 칸 (8월, 5년 평균)"),
    "far": {"title": "가장 멀리 떨어진 두 지점 · 8월 평균 수온",
            "html": svg_map(mean_aug, float(np.nanmin(mean_aug)), float(np.nanmax(mean_aug)), SEQ, "남서와 북동",
                            [(SW, "남서", A), (NE, "북동", B)])
            + legend(SEQ, float(np.nanmin(mean_aug)), float(np.nanmax(mean_aug)), "붉을수록 따뜻함")},
    "busan8": diff_panel(diff_from(BUSAN, aug), [(BUSAN, "부산 앞", "#102a3c"), (top_aug, "차이 최대", "#111")],
                         "파랑: 그 칸이 더 따뜻함 · 빨강: 부산 앞이 더 따뜻함", "부산 앞 - 각 칸 (8월)"),
    "busan2": diff_panel(diff_from(BUSAN, feb), [(BUSAN, "부산 앞", "#102a3c"), (top_feb, "차이 최대", "#111")],
                         "파랑: 그 칸이 더 따뜻함 · 빨강: 부산 앞이 더 따뜻함", "부산 앞 - 각 칸 (2월)"),
}


# ---------- 그래프 ----------
def nice_ticks(lo, hi):
    step = next(s for s in (0.5, 1, 2, 5, 10) if (hi - lo) / s <= 5)
    return np.arange(np.floor(lo / step) * step, np.ceil(hi / step) * step + step / 2, step)


def frame(lo, hi, labels, title):
    ticks = nice_ticks(lo, hi)
    lo, hi = ticks[0], ticks[-1]
    width, left, step = 520, 40, 470 / len(labels)

    def y(v):
        return 30 + (hi - v) / (hi - lo) * 180

    out = [f'<svg class="chart" viewBox="0 0 {width} 244" role="img" aria-label="{title}">']
    for t in ticks:
        out.append(f'<line x1="{left}" x2="{left + 470}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="{"zero" if t == 0 else "grid"}"/>'
                   f'<text x="{left - 6}" y="{y(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    xs = [left + step * (i + .5) for i in range(len(labels))]
    out += [f'<text x="{x:.1f}" y="234" text-anchor="middle">{s}</text>' for x, s in zip(xs, labels)]
    return out, xs, y, step


def bars(values, labels, title):
    out, xs, y, step = frame(min(0, min(values)) * 1.18, max(0, max(values)) * 1.18, labels, title)
    for x, v, s in zip(xs, values, labels):
        w = step * .56
        top, h = min(y(v), y(0)), max(abs(y(v) - y(0)), 1.5)
        out.append(f'<rect x="{x - w / 2:.1f}" y="{top:.1f}" width="{w:.1f}" height="{h:.1f}" rx="3" '
                   f'fill="{RED if v > 0 else BLUE}"><title>{s}: {v:+.2f}°C</title></rect>'
                   f'<text x="{x:.1f}" y="{y(v) + (-6 if v > 0 else 14):.1f}" text-anchor="middle" class="val">'
                   f'{v:+.{2 if len(values) < 8 else 1}f}</text>')
    return figure(title, "".join(out) + "</svg>")


def lines(series, labels, title):
    every = np.concatenate([v for _, v, _ in series])
    out, xs, y, _ = frame(every.min() - .6, every.max() + .6, labels, title)
    for k, (name, values, color) in enumerate(series):
        other = series[1 - k][1]
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="'
                   + " ".join(f"{x:.1f},{y(v):.1f}" for x, v in zip(xs, values)) + '"/>')
        for x, v, o, s in zip(xs, values, other, labels):
            out.append(f'<circle cx="{x:.1f}" cy="{y(v):.1f}" r="4.5" fill="{color}"><title>{name} {s}: {v:.2f}°C</title></circle>'
                       f'<text x="{x:.1f}" y="{y(v) + (-9 if v >= o else 17):.1f}" text-anchor="middle" class="val">{v:.2f}</text>')
    keys = "".join(f'<span><i style="background:{c}"></i>{n}</span>' for n, _, c in series)
    return figure(title, f'<div class="keys">{keys}</div>' + "".join(out) + "</svg>")


def figure(title, body):
    return f"<figure><figcaption>{title}</figcaption>{body}</figure>"


def two_points(a, b, names, month, title):
    x, y = pair(a, b, month)
    return ('<div class="duo">'
            + lines([(names[0], x, A), (names[1], y, B)], YEARS, f"{title} 평균 수온 (°C)")
            + bars(x - y, YEARS, f"{title} 차이: {names[0]} - {names[1]} (°C)") + "</div>")


def small_maps(fields, names, title):
    """서쪽 지점 - 각 칸. 같은 색 눈금을 쓰는 작은 지도 모음."""
    diffs = [(cell(f, W) - f).values for f in fields]
    m = max(float(np.nanmax(np.abs(d))) for d in diffs)
    marks = [(W, "", "#102a3c"), (E, "", "#fff")]
    body = "".join(f'<div><span>{n}</span>{svg_map(d, -m, m, DIV, f"{title} {n}", marks, small=True)}</div>'
                   for d, n in zip(diffs, names))
    return figure(title, f'<div class="small">{body}</div>' + legend(DIV, -m, m, "검은 점: 서쪽 지점 · 흰 점: 동쪽 지점"))


def jump(key):
    return f'<button type="button" class="jump" data-map="{key}">왼쪽 지도에서 보기: {panels[key]["title"]}</button>'


west8, east8 = pair(W, E, 8)
diff8 = west8 - east8
west_all, east_all = pair(W, E, None)
west24 = sst.sel(lat=W[0], lon=W[1], time="2024")
east24 = sst.sel(lat=E[0], lon=E[1], time="2024")
keep = west24.notnull() & east24.notnull()
by_month = (west24 - east24).where(keep).groupby("time.month").mean("time").values

# 원본 그림 13개를 순서대로 바꿀 내용
replacements = [
    bars(diff8, YEARS, "연도별 8월 평균 수온 차이: 서쪽 - 동쪽 (°C)"),
    jump("west"),
    small_maps([annual.sel(year=y) for y in YEARS], YEARS, "연도별 연평균 차이 지도 (서쪽 - 각 칸)"),
    small_maps([monthly24.sel(month=m) for m in range(1, 13)], [f"{m}월" for m in range(1, 13)], "2024년 월평균 차이 지도 (서쪽 - 각 칸)"),
    '<div class="duo">' + bars(west_all - east_all, YEARS, "연도별 연평균 차이 (°C)")
    + bars(by_month, [f"{m}" for m in range(1, 13)], "2024년 월별 차이 (°C, 가로축: 월)") + "</div>",
    two_points(SW, NE, ("남서", "북동"), 8, "8월"),
    two_points(SW, NE, ("남서", "북동"), 2, "2월"),
    jump("pos"),
    two_points(BUSAN, FAR, ("부산 앞", "먼 바다"), 8, "8월"),
    jump("busan8"),
    two_points(BUSAN, top_aug, ("부산 앞", "차이 최대 칸"), 8, "8월"),
    jump("busan2"),
    two_points(BUSAN, top_feb, ("부산 앞", "차이 최대 칸"), 2, "2월"),
]

# ---------- 검산: 원본 표의 숫자를 다시 계산한 값과 대조 ----------
rows = [[re.sub("<.*?>", "", c) for c in re.findall(r"<t[hd]>(.*?)</t[hd]>", r)]
        for r in re.findall(r"<tr>(.*?)</tr>", source)]
checks = []


def check(label, found, computed):
    for text, value in zip(found, computed):
        checks.append((label, text, abs(float(text) - float(value)) <= 0.0051))


data_rows = [r for r in rows if not r[0].isalpha() or r[0] in ("8월", "2월")]
named = {}
for r in rows:
    named.setdefault(r[0], []).append(r[1:])
check("8월 서-동", named["차이 (°C)"][0], diff8)
check("연평균 서-동", named["차이 (°C)"][1], west_all - east_all)
check("부산-먼바다", named["차이 (°C)"][2], np.subtract(*pair(BUSAN, FAR, 8)))
check("부산 앞", named["부산 앞 (°C)"][0], pair(BUSAN, FAR, 8)[0])
check("먼 바다", named["먼 바다 (°C)"][0], pair(BUSAN, FAR, 8)[1])
check("2024 월별", next(rows[i + 1] for i, r in enumerate(rows) if r[0] == "1월"), by_month)
check("남서-북동 8월", named["8월"][0][:5], np.subtract(*pair(SW, NE, 8)))
check("남서-북동 2월", named["2월"][0][:5], np.subtract(*pair(SW, NE, 2)))
check("부산 최대칸 8월", named["8월"][1][2:7], np.subtract(*pair(BUSAN, top_aug, 8)))
check("부산 최대칸 2월", named["2월"][1][2:7], np.subtract(*pair(BUSAN, top_feb, 2)))
for name, point in (("차이 작음", (35.375, 129.625)), ("차이 큼", (33.125, 128.125))):
    check(name, named[name][0][2:], cell(aug, W) - cell(aug, point))
bad = [c for c in checks if not c[2]]

# ---------- 페이지 ----------
body = source[source.index("<h2>"):source.index("</body>")]
parts = re.split(r"<figure>.*?</figure>", body, flags=re.S)
assert len(parts) == len(replacements) + 1, f"원본 그림 수가 {len(parts) - 1}개로 바뀌었습니다."
body = parts[0] + "".join(r + p for r, p in zip(replacements, parts[1:]))

# 각 h2 구역을 카드로 감싸고, 읽는 위치에 맞춰 왼쪽 지도를 바꾼다.
section_map = ["pos", "pos", "pos", "west", "west", "far", "pos", "busan8", "pos"]
sections = [s for s in re.split(r"(?=<h2>)", body) if s.strip()]
body = "".join(f'<section class="card" data-map="{section_map[i]}">{s}</section>' for i, s in enumerate(sections))

verdict = re.search(r'<p class="verdict">(.*?)</p>', source, re.S).group(1)
verdict = re.sub(r"<b>.*?</b>\s*", "", verdict)
spread = diff8.max() - diff8.min()
maps = "".join(f'<div class="panel" id="map-{k}"{"" if k == "pos" else " hidden"}><h3>{v["title"]}</h3>{v["html"]}</div>'
               for k, v in panels.items())
tabs = "".join(f'<button type="button" data-map="{k}">{n}</button>' for k, n in
               zip(panels, ["지점 위치", "서쪽 기준", "남서·북동", "부산 8월", "부산 2월"]))

page = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>부산 바다 수온 브리핑</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f3f7f9;color:#102a3c;font-family:"Noto Sans KR","Malgun Gothic",sans-serif;line-height:1.7}}
.wrap{{max-width:1328px;margin:0 auto;padding:40px 32px}}
header small{{color:#5a6f7e}}
h1{{margin:4px 0 8px;font-size:38px;line-height:1.3;letter-spacing:-1px;word-break:keep-all}}
h1 em{{font-style:normal;color:{RED}}}
header p{{margin:0;max-width:860px;color:#3d5466;word-break:keep-all}}
.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin:24px 0}}
.card,.stat,aside{{background:#fff;border-radius:20px}}
.stat{{padding:18px 24px;color:#5a6f7e;font-size:13px}}
.stat b{{display:block;font-size:36px;color:#102a3c;line-height:1.3;white-space:nowrap}}
.layout{{display:grid;grid-template-columns:minmax(0,450px) minmax(0,1fr);gap:24px;align-items:start}}
aside{{position:sticky;top:16px;padding:16px;max-height:calc(100vh - 32px);overflow:auto}}
aside h3{{margin:10px 0 8px;font-size:14px}}
.tabs{{display:flex;flex-wrap:wrap;gap:6px}}
button{{font:inherit;font-size:13px;cursor:pointer;border:1px solid #b9cad6;background:#fff;color:#102a3c;border-radius:20px;padding:4px 12px}}
button[aria-pressed=true]{{background:#102a3c;border-color:#102a3c;color:#fff}}
.map{{display:block;width:100%;height:auto;border-radius:12px}}
aside .map{{max-height:calc(100vh - 220px);margin:0 auto}}
.mark{{font-size:21px;font-weight:700;fill:#102a3c;paint-order:stroke;stroke:#fff;stroke-width:6px}}
.legend{{font-size:11px;color:#5a6f7e;margin-top:8px}}
.legend i{{display:block;height:10px;border-radius:5px}}
.legend div{{display:flex;justify-content:space-between}} .legend p{{margin:2px 0 0}}
main{{display:flex;flex-direction:column;gap:24px}}
.card{{padding:22px 24px;scroll-margin-top:16px}}
.card h2{{margin:0 0 10px;font-size:18px}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;margin:8px 0;font-size:13px;font-variant-numeric:tabular-nums}}
th,td{{padding:8px 6px;text-align:right;border-top:1px solid #dbe4ea;white-space:nowrap}}
th{{border-top:0;color:#5a6f7e;font-weight:500}} th:first-child,td:first-child{{text-align:left}}
figure{{margin:16px 0;min-width:0}} figcaption{{font-size:13px;font-weight:700;margin-bottom:4px}}
.chart{{display:block;width:100%;height:auto;max-width:620px}}
.chart text{{font-size:12px;fill:#5a6f7e}} .chart .val{{fill:#102a3c;font-size:11.5px}}
.grid{{stroke:#e4ebf0}} .zero{{stroke:#8c9aa3}}
.duo{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}}
.keys{{display:flex;gap:14px;font-size:12px}} .keys i{{display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:5px}}
.small{{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:10px}}
.small span{{font-size:12px;color:#5a6f7e}}
.jump{{margin:8px 0}}
footer{{margin-top:24px;font-size:12px;color:#5a6f7e}}
@media(max-width:900px){{.wrap{{padding:20px 14px}} h1{{font-size:26px}} .stats{{grid-template-columns:1fr;gap:10px}}
.layout{{grid-template-columns:minmax(0,1fr)}} aside{{position:static;max-height:none}} aside .map{{max-height:none}} .card{{padding:18px 14px}}}}
</style></head><body><div class="wrap">
<header><small>부산 바다 수온 브리핑 · 2020~2024년 · 같은 달의 두 지점 평균 차이는 해마다 비슷한가?</small>
<h1>8월의 서쪽·동쪽 수온 차이는 <em>해마다 비슷하지 않습니다</em></h1>
<p>{verdict}</p></header>
<div class="stats">
<div class="stat">5년 사이 차이의 폭 (8월, 서쪽 - 동쪽)<b style="color:{RED}">{spread:.2f}°C</b>"비슷하다"의 기준은 1°C 이내</div>
<div class="stat">가장 작은 해와 큰 해<b>{diff8.min():+.2f} ~ {diff8.max():+.2f}°C</b>{YEARS[int(diff8.argmin())]}년 / {YEARS[int(diff8.argmax())]}년</div>
<div class="stat">2024년 8월 차이<b>{diff8[-1]:+.2f}°C</b>서쪽 {west8[-1]:.2f} · 동쪽 {east8[-1]:.2f}</div>
</div>
<div class="layout"><aside><div class="tabs">{tabs}</div>{maps}</aside><main>{body}</main></div>
<footer>자료: NOAA/OAR/PSL OISST v2.1 일평균 해수면 온도 (0.25° 격자, 수업용 부분 자료). 해안선은 위치 참고용으로 손으로 근사한 것입니다.</footer>
</div>
<script>
function show(key) {{
  document.querySelectorAll(".panel").forEach(p => p.hidden = p.id !== "map-" + key);
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-pressed", b.dataset.map === key));
}}
document.querySelectorAll("button[data-map]").forEach(b => b.onclick = () => {{
  show(b.dataset.map);
  if (b.classList.contains("jump") && matchMedia("(max-width:900px)").matches) document.querySelector("aside").scrollIntoView();
}});
const cards = [...document.querySelectorAll("section[data-map]")];
let current;
addEventListener("scroll", () => {{
  const card = cards.filter(c => c.getBoundingClientRect().top < innerHeight * .4).pop() || cards[0];
  if (card !== current) {{ current = card; show(card.dataset.map); }}
}}, {{passive: true}});
show("pos");
</script>
</body></html>"""

out = HERE / "report.html"
out.write_text(page, encoding="utf-8")
print(f"{out} ({out.stat().st_size / 1e6:.2f} MB)")
print(f"원본 표 대조 {len(checks)}개, 불일치 {len(bad)}개", bad[:10])
