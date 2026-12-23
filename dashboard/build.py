"""부산 수온 대시보드 만들기: 2일차 자료를 읽어 dashboard.html 한 파일로 만든다.

실행: C:\\ocean-ai\\.venv\\Scripts\\python.exe C:\\ocean-ai\\work\\dashboard\\build.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "labs" / "day02"

with xr.open_dataset(DATA / "busan_2020_2024.nc", engine="scipy") as ds:
    sst = ds["sst"].load()

dates = [str(d) for d in sst.time.values.astype("datetime64[D]")]
lat = [float(v) for v in sst.lat.values]
lon = [float(v) for v in sst.lon.values]
values = sst.values  # (날짜, 위도, 경도)

# 검산: 같은 기간의 격자 CSV와 NetCDF 값을 칸마다 대조한다.
checked = mismatched = 0
with (DATA / "busan_sst_grids.csv").open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        a = values[dates.index(row["date"]), lat.index(float(row["latitude"])),
                   lon.index(float(row["longitude"]))]
        b = float(row["sst_c"] or "nan")
        checked += 1
        if not np.isclose(a, b, atol=0.005, equal_nan=True):
            mismatched += 1

payload = {
    "dates": dates,
    "lat": lat,
    "lon": lon,
    # 0.01°C 단위 정수로 담아 파일을 줄인다. 값이 없으면 null.
    "sst": [None if np.isnan(v) else int(round(float(v) * 100)) for v in values.ravel()],
    "check": {"checked": checked, "mismatched": mismatched},
}

template = (HERE / "template.html").read_text(encoding="utf-8")
out = HERE / "dashboard.html"
out.write_text(template.replace("__DATA__", json.dumps(payload, separators=(",", ":"))),
               encoding="utf-8")
print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")
print(f"CSV 대조 {checked}칸, 불일치 {mismatched}칸")
