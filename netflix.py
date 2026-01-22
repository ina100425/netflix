import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from PIL import Image
from matplotlib.colors import ListedColormap

#---------------------------------------------------------------------------------

# 데이터 불러오기
path = "./Netflix_Dataset.csv"
netflix_data = pd.read_csv(path) # netflix_data = pd.read_csv("./Netflix_Dataset.csv")

#---------------------------------------------------------------------------------

# 피처 엔지니어링 : 원래 데이터로부터 도메인 지식을 활용하여 새로운 변수를 만들거나 기존 변수를 변환
netflix_data["date_added"] = pd.to_datetime(netflix_data["Release_Date"].str.strip())
    # Release_Date의 자료를 object에서 날짜 데이터로 변환
netflix_data["year_added"] = netflix_data["date_added"].dt.year # 새로운 변수로 연도 추출
netflix_data["month_added"] = netflix_data["date_added"].dt.month # 새로운 변수로 월 추출

# 결측치 처리
netflix_data = netflix_data.fillna("No Data")
print(netflix_data.isnull().sum()) # 결측치가 있는 칸의 총 갯수

#---------------------------------------------------------------------------------

# Netflix 상징색
netflix_palette = ["#E50914", "#B9090B", "#831010", "#941100", "#520D0D"]
sns.set_palette(sns.color_palette(netflix_palette))
sns.palplot(netflix_palette)

#---------------------------------------------------------------------------------

# 시청 등급 매핑
age_group_map = {
    "TV-MA" :  "Adults", # 성인 (청소년 관람 불가)
    "R" : "Adults", # 성인 (청소년 관람 불가)
    "NC-17" : "Adults", # 성인 (청소년 관람 불가)
    "TV-14" : "Teens", # 13세 이상
    "PG-13" : "Teens", # 14세 이상
    "TV-PG" : "Older Kids", # 12세 이상
    "PG" : "Older Kids", # 12세 이상
    "TV-Y" : "Kids", # 전체 관람가
    "TV-Y7" : "Kids", # 7세 이상
    "TV-G" : "Kids", # 전체 관람가
    "G" : "Kids", # 전체 관람가
    "NR" : "Unknown", # 등급 없음
    "UR" : "Unknown", # 등급 없음
    "No Data" : "Unknown" # 결측치
}
netflix_data["age_group"] = netflix_data["Rating"].map(age_group_map)

#---------------------------------------------------------------------------------

# 기묘한 이야기 검색 (Stranger Things)
search_title = "Stranger Things" # 검색어를 변수로 받기
search_results = netflix_data[netflix_data["Title"].str.contains(search_title, case = False)]
    # 문자열 중 Title에 포함되어 있는 거 찾기, case = False : 대소문자 구분 x
print(search_results[["Title", "Country", "Rating", "Type"]])

#---------------------------------------------------------------------------------

# TV Show와 Movie의 비율 시각화
    # 데이터 설정
ratio = netflix_data["Category"].value_counts()
labels = ratio.index
colors = ["#B9090B", "#520D0D"] # 색상 설정
explode = [0.03, 0.03]              # 조각 사이 간격

# 1. 도화지 크기 설정
fig, ax = plt.subplots(figsize=(5, 5), facecolor='white')

# 2. 파이 차트 그리기
patches, texts, autotexts = ax.pie(
    ratio, 
    labels=labels,              # 라벨을 직접 파이 차트에 표시
    autopct='%1.1f%%', 
    startangle=100,             # 시작 각도
    colors=colors, 
    explode=explode,
    pctdistance=0.65,           # 퍼센트 글자를 파이 안쪽에 배치
    labeldistance=1.1,          # 라벨 글자를 파이 바깥쪽에 배치
    shadow=False,               # 그림자 효과 설정
    textprops={'fontsize': 12, 'fontweight': 'bold', 'color': 'black'} # 라벨 텍스트 스타일
)

# 3. 퍼센트 글자 스타일링
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(13)
    autotext.set_weight('bold')

# 4. 제목 설정
plt.title("Movies & TV Shows", 
          fontsize=16, 
          fontweight='bold', 
          pad=10, 
          color='#221F1F',
          loc='center')

plt.axis('equal') # 원형 유지
plt.show()

#---------------------------------------------------------------------------------

# 연도별, 월별 TV Show와 Movie 비율 시각화
# netflix_data["year_added"], netflix_data["month_added"]

# 공통 색상 설정
colors = ["#B9090B", "#520D0D"]

# 데이터 집계
year_data = netflix_data.groupby(['year_added', 'Category']).size().unstack(fill_value=0)
clean_month_data = netflix_data[netflix_data["month_added"] != "No Data"]
month_data = clean_month_data.groupby(['month_added', 'Category']).size().unstack(fill_value=0)

# 비율 변환
year_ratio = year_data.divide(year_data.sum(axis=1), axis=0) * 100
month_ratio = month_data.divide(month_data.sum(axis=1), axis=0) * 100

# --- (1) 연도별 그래프 ---
fig1, ax1 = plt.subplots(figsize=(12, 6), facecolor='white')

# 인덱스를 문자열로 변환하여 dtypes 호환성 문제 해결
years = year_ratio.index.astype(str) 

ax1.bar(years, year_ratio['Movie'], color=colors[0], label='Movie', width=0.7)
ax1.bar(years, year_ratio['TV Show'], bottom=year_ratio['Movie'], color=colors[1], label='TV Show', width=0.7)

ax1.set_title("Yearly Content Ratio: Movie vs TV Show", fontsize=18, fontweight='bold', pad=20)
ax1.set_xlabel("Year", fontsize=12)
ax1.set_ylabel("Percentage (%)", fontsize=12)

# X축 라벨이 너무 많으면 겹칠 수 있으니 살짝 회전 (선택 사항)
plt.xticks(rotation=45) 

ax1.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()

# --- (2) 월별 그래프 ---
ffig2, ax2 = plt.subplots(figsize=(12, 6), facecolor='white')

# 이제 month_ratio의 인덱스는 순수하게 1~12월 숫자입니다.
months_idx = month_ratio.index 

ax2.bar(months_idx.astype(str), month_ratio['Movie'], color=colors[0], label='Movie', width=0.7)
ax2.bar(months_idx.astype(str), month_ratio['TV Show'], bottom=month_ratio['Movie'], color=colors[1], label='TV Show', width=0.7)

ax2.set_title("Monthly Content Ratio: Movies & TV Shows", fontsize=18, fontweight='bold', pad=20)
ax2.set_xlabel("Month", fontsize=12)
ax2.set_ylabel("Percentage (%)", fontsize=12)

# X축 라벨을 Jan~Dec로 정확히 매핑
month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
ax2.set_xticks(range(len(month_ratio))) # 0부터 11까지 눈금 생성
ax2.set_xticklabels(month_labels, rotation=0) # 12개의 이름을 순서대로 입힘

ax2.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()

#---------------------------------------------------------------------------------

# 나라별 타겟팅 연령 시각화 (히트맵)

# 1. 시각화할 상위 10개국 추출 (데이터가 너무 많으면 지저분해지므로 상위 국가만 선정)
top_countries = netflix_data[netflix_data['Country'] != 'No Data']['Country'].value_counts().head(10).index

# 2. 해당 국가들만 필터링 후 나라별/연령대별 데이터 집계
df_heatmap = netflix_data[netflix_data['Country'].isin(top_countries)]
df_heatmap = pd.crosstab(df_heatmap['Country'], df_heatmap['age_group'])

# 3. 데이터 정규화 (나라마다 콘텐츠 수가 다르므로 비율(%)로 변환해야 공정한 비교가 가능합니다)
df_heatmap_ratio = df_heatmap.div(df_heatmap.sum(axis=1), axis=0)

# 4. 히트맵 그리기
plt.figure(figsize=(12, 8), facecolor='white')

# 미리 정의하신 netflix_palette를 활용한 커스텀 컬러맵 생성 (연하게 시작해서 진한 레드로)
heatmap_cmap = sns.light_palette("#B9090B", as_cmap=True)

sns.heatmap(df_heatmap_ratio, 
            annot=True,            # 실제 비율 숫자 표시
            fmt=".1%",             # 소수점 한자리 퍼센트 형식
            cmap=heatmap_cmap,     # 넷플릭스 레드 계열 컬러맵
            linewidths=1,          # 칸 사이 간격
            cbar_kws={'label': 'Target Ratio'},
            annot_kws={"weight": "bold"}) # 글자 두껍게

# 5. 디자인 디테일 설정
plt.title("Target Age Group by Country (Top 10 Countries)", 
          fontsize=20, 
          fontweight='bold', 
          pad=25, 
          color='#221F1F')

plt.xlabel("Age Group", fontsize=14, fontweight='bold', labelpad=15)
plt.ylabel("Country", fontsize=14, fontweight='bold', labelpad=15)

plt.xticks(fontsize=12)
plt.yticks(rotation=0, fontsize=12)

plt.tight_layout()
plt.show()

#---------------------------------------------------------------------------------

# 워드클라우드 (키워드 시각화)
try:
    custom_cmap = ListedColormap(netflix_palette)
    text = " ".join(netflix_data["Title"])
    mask = np.array(Image.open("./netflix_logo.jpg"))
    wordcloud = WordCloud(background_color = "white",width = 1400, height = 1400,
                          max_words = 400, mask = mask, colormap = custom_cmap, collocations = False,
                          scale = 2, prefer_horizontal = 0.5, margin = 0, repeat = True, random_state = True,
                          relative_scaling = 0.6, min_font_size = 10).generate(text)
    plt.figure(figsize = (15, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.show()

except FileNotFoundError:
    print("이미지 파일을 찾을 수 없습니다.")