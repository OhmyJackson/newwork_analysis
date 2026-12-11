# 부산 자동차 도로망 · 인구·종사자 가중 OD 분석

부산시 방향별 자동차 도로에서 주거인구 가중 출발지와 사업체 종사자 가중 도착지를 연결해 링크별 매개중심성과 경로강제성을 계산한다.

## 입력과 표본

| 입력 | 표본에서의 역할 |
| --- | --- |
| 부산 경계 안의 OpenStreetMap 자동차 도로 | 교량과 섬의 연결 도로를 포함한 방향별 링크망 |
| 2026년 11월 행정동별 주민등록인구 | 출발지의 행정동 선택 가중치 |
| 2024년 집계구 인구와 2025년 2분기 집계구 경계 | 행정동 인구를 동 내부에 배분하고 집계구 내부에서 면적 균등 무작위 출발점 생성 |
| 2024년 SGIS 사업체 종사자 수, 100 m 격자 | 격자 선택 확률을 정하고 격자 내부에서 무작위 도착점 생성 |
| 2026년 12월 1일 국가교통정보센터 표준노드링크 | OSM 속도·차로 결측 보완과 방향별 속성 확인 |

출발지와 도착지를 각각 10,000개 추출하고 번호순으로 짝짓는다. 각 점은 대응하는 도로의 링크 내부 위치에 접속한다. 두 방향이 같은 물리적 링크를 공유하면 접속 위치를 공유하고, 각 방향의 구간 비용은 별도로 배분한다.

데이터 출처는 [OpenStreetMap](https://www.openstreetmap.org/copyright), [행정안전부 주민등록 인구통계](https://jumin.mois.go.kr/statMonth.do), [SGIS 자료제공](https://sgis.mods.go.kr/view/pss/openDataIntro), [국가교통정보센터 표준노드링크](https://www.its.go.kr/opendata/nodelinkFileSDownload/DF_223/0)다.

## 비용과 지표

- 방향별 링크 비용은 `3.6 × 링크 길이(m) / 제한속도(km/h) × 차로 보정계수 × 도로 등급 보정계수`로 계산한다. 제한속도는 OSM, 매칭된 표준노드링크, 등급별 대표값 순으로 보완한다. 차로 보정에는 등급별 대표 차로 수 대비 해당 방향의 차로 수를 사용한다. 제한속도와 보정계수로 계산한 일반화 비용이다.
- **매개중심성**은 유효 OD마다 최적 경로가 해당 링크를 이용하는 확률을 합산하고 유효 OD 수로 나눈 값이다. 비용이 같은 최적 경로는 균등하게 나눈다.
- **경로강제성**은 각 OD에 대해 두 번째 단순 경로와 첫 번째 단순 경로의 비용비 `L2/L1`을 계산하고, 최적 경로에 해당 링크가 포함되는 OD의 비율값을 산술평균한다. 비용이 같은 두 경로에는 1이 부여된다. 해당 링크를 지나는 OD 중 하나라도 두 번째 단순 경로가 없으면 링크의 경로강제성을 무한대로 표시한다. 결과 파일의 `forcedness_is_infinite` 필드가 1인 행의 `forcedness` 값은 비어 있다.
- 상위 1%와 5%는 표본에서 이용된 방향별 링크를 기준으로 집계하며 경계 순위의 동점을 포함한다. 길이 비율의 분모는 전체 방향별 도로망 길이다.

## 실행

Python 3.12와 C# `record struct`를 컴파일할 수 있는 PowerShell 7.4 이상을 사용한다. 이 폴더를 작업 디렉터리로 한다.

```powershell
python -m pip install -r requirements.txt
python weighted_od.py prepare --roads busan_osm_20261210.gpkg --costs busan_edge_costs_its_20261201.gpkg --origins busan_origin_weights_202611.gpkg --destinations busan_destination_weights_2024.gpkg --output outputs
pwsh -File run_weighted_od.ps1 -Output outputs -Threads 8
python weighted_od.py report --roads busan_osm_20261210.gpkg --output outputs
```

기존 OD의 링크 및 접속 위치를 그대로 쓰려면 첫 번째 분석 단계에 `--existing-od path/to/busan_od_analysis.gpkg`를 지정한다. 입력 파일에는 `weighted_od` 테이블이 필요하다.

출력은 `weighted_edge_scores.gpkg`의 링크별 지표 및 순위, `weighted_od.csv`의 OD별 비용 및 도달 상태, `weighted_summary.json`의 상위 링크 집계다.

### 중간 GeoPackage 생성

원자료를 확보한 뒤 스크립트가 읽는 파일명과 폴더를 맞춘다. OSM PBF에는 부산 경계 관계 2396450의 멤버가 포함되어 있어야 한다. 표준노드링크 압축을 풀어 `MOCT_LINK.shp`와 `MOCT_NODE.shp`가 있는 폴더를 지정한다. 교량별 보정은 연구에 사용한 OSM 스냅샷의 링크에 맞춰 검토했으므로, 다른 시점 데이터에는 링크 대응을 다시 확인해야 한다.

```powershell
python build_busan_osm.py data/south-korea.osm.pbf busan_osm_20261210.gpkg
python audit_busan_edge_costs.py data/nodelink
python busan_resident_origins.py data/mois_busan_202611.csv busan_residents_202611.json
python build_busan_origin_weights.py data/adm_code.xls --samples 10000 --seed 20261211
python build_busan_destination_weights.py --samples 10000 --seed 20261212
```

집계구 인구와 사업체 종사자 통계는 `data/_census_reqdoc_1796972258008.zip`, 집계구 경계는 `data/bnd_oa_21_2025_2Q.zip`, 격자 경계는 `data/_grid_border_grid_2025_grid_마라_grid_마라.zip`와 `data/_grid_border_grid_2025_grid_마마_grid_마마.zip`에서 읽는다. 행정구역 코드 자료는 2025년 6월 시트를 사용한다. 원자료 및 결과 파일은 각 제공처에서 확보해 로컬에서 사용한다.
