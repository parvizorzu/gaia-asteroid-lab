
import streamlit as st
import duckdb
import pandas as pd
import plotly.express as px
import os
import google.generativeai as genai
from streamlit.components.v1 import html

# --- КОНФИГУРАЦИЯ СТРАНИЦЫ ---
st.set_page_config(
    page_title="Gaia DR3 Asteroid Lab Pro",
    page_icon="☄️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- КАСТОМНЫЙ СТИЛЬ (CSS) ---
st.markdown("""
    <style>
    .main { background-color: #020617; }
    .stMetric {
        background: rgba(30, 41, 59, 0.4);
        padding: 15px;
        border-radius: 12px;
        border: 1px solid rgba(99, 102, 241, 0.2);
    }
    div[data-testid="stExpander"] {
        border-radius: 12px;
        background: rgba(15, 23, 42, 0.5);
    }
    .report-card {
        background: rgba(99, 102, 241, 0.05);
        border-left: 4px solid #6366f1;
        padding: 15px;
        border-radius: 8px;
        color: #e2e8f0;
        font-style: italic;
    }
    </style>
""", unsafe_allow_html=True)

# --- ФУНКЦИЯ ИИ-ОТЧЕТА ---
def get_ai_report(name, obs, spectra, sci_val):
    # Пытаемся взять ключ из secrets или env
    api_key = st.secrets.get("API_KEY") or os.getenv("API_KEY")
    if not api_key:
        return "⚠️ API_KEY не настроен. Пожалуйста, добавьте ключ в Streamlit Secrets или переменные окружения."
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-flash')
        prompt = f"""
        Ты эксперт миссии Gaia DR3. Проанализируй астероид {name}.
        Данные: {obs} наблюдений, {spectra} спектров, научная ценность {sci_val}%.
        Напиши краткий научный вывод на русском языке (2-3 предложения), почему этот объект важен.
        """
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Не удалось сгенерировать отчет: {str(e)}"

# --- ЗАГРУЗКА ДАННЫХ ---
@st.cache_data
def load_data():
    # Поиск базы в разных местах (локально и в проекте)
    possible_paths = [
        'asteroids_gaia.db',
        'gaia_asteroid_project/asteroids_gaia.db',
        '/Users/parviziorzukul/Desktop/gaia_asteroid_project/asteroids_gaia.db'
    ]
    
    db_path = None
    for p in possible_paths:
        if os.path.exists(p):
            db_path = p
            break
            
    if not db_path:
        return None, "❌ Файл базы данных не найден. Убедитесь, что asteroids_gaia.db лежит в корневой папке."

    try:
        con = duckdb.connect(db_path)
        tables = con.execute("SHOW TABLES").fetchall()
        if not tables:
            return None, "❌ База данных пуста (нет таблиц)."
        
        # Автоматически находим таблицу asteroids или берем первую
        target_table = 'asteroids' if ('asteroids',) in tables else tables[0][0]
        df = con.execute(f"SELECT * FROM {target_table}").df()
        con.close()
        
        # Переименование колонок для универсальности
        col_map = {
            'observations': 'num_of_obs', 'num_obs': 'num_of_obs',
            'spectra': 'num_of_spectra', 'num_spec': 'num_of_spectra'
        }
        df = df.rename(columns=col_map)
        
        # Досчитываем ценность если нужно
        if 'sci_value' not in df.columns:
            df['sci_value'] = (df['num_of_spectra'] / df['num_of_obs'] * 100).round(2)
        
        return df, None
    except Exception as e:
        return None, f"❌ Ошибка подключения: {str(e)}"

# --- ИНТЕРФЕЙС ---
df, error = load_data()

if error:
    st.error(error)
    st.info("💡 Совет: Если вы запускаете это в облаке, файл .db должен быть загружен в ваш GitHub репозиторий.")
    st.stop()

# --- ВЕРХНЯЯ ПАНЕЛЬ ---
st.title("☄️ Gaia DR3 Asteroid Lab Pro")
st.caption(f"Анализ на основе {len(df)} объектов из Data Release 3")

# Метрики
m1, m2, m3, m4 = st.columns(4)
m1.metric("База объектов", f"{len(df):,}")
m2.metric("Макс. спектров", int(df['num_of_spectra'].max()))
m3.metric("Средний вес", f"{df['sci_value'].mean():.2f}%")
m4.metric("Топ-кандидаты", len(df[df['sci_value'] > 12]))

# --- БОКОВАЯ ПАНЕЛЬ ---
with st.sidebar:
    st.header("🔍 Инструменты")
    search = st.text_input("Найти астероид (Имя или MPC):", placeholder="Напр. Ceres или 643")
    
    st.divider()
    min_obs = st.slider("Фильтр по наблюдениям", 0, 1000, 20)
    
    if st.button("🔄 Сбросить кэш данных"):
        st.cache_data.clear()
        st.rerun()

# --- ПОИСК И ДЕТАЛИ ---
if search:
    res = df[df['denomination'].str.contains(search, case=False, na=False) | 
             df['number_mp'].astype(str).str.contains(search)]
    
    if not res.empty:
        obj = res.iloc[0]
        st.subheader(f"✨ Экспертный разбор: {obj['denomination']}")
        
        col_stats, col_ai = st.columns([1, 1.5])
        
        with col_stats:
            st.markdown(f"""
            **Параметры:**
            - MPC: `{obj['number_mp']}`
            - Наблюдений: `{obj['num_of_obs']}`
            - Спектров: `{obj['num_of_spectra']}`
            - Ценность: **{obj['sci_value']}%**
            """)
            nasa_url = f"https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html#/?sstr={obj['number_mp']}&view=VOP"
            st.link_button("Открыть в NASA JPL ↗️", nasa_url, type="primary", use_container_width=True)

        with col_ai:
            with st.spinner("🤖 ИИ анализирует данные..."):
                report = get_ai_report(obj['denomination'], obj['num_of_obs'], obj['num_of_spectra'], obj['sci_value'])
                st.markdown(f"<div class='report-card'>{report}</div>", unsafe_allow_html=True)

        # Орбита
        st.write("---")
        st.write("### 🌌 3D Визуализация орбиты (NASA)")
        html(f"""
            <iframe src="{nasa_url}" width="100%" height="550px" style="border: 1px solid #333; border-radius: 15px;"></iframe>
        """, height=570)
    else:
        st.warning("Объект не найден в текущей базе.")

# --- ГРАФИК ---
st.divider()
st.subheader("📊 Карта научного приоритета")

filtered_df = df[df['num_of_obs'] >= min_obs].head(3000)
fig = px.scatter(
    filtered_df, 
    x="num_of_obs", 
    y="num_of_spectra", 
    color="sci_value", 
    size="sci_value",
    hover_name="denomination",
    color_continuous_scale="Viridis",
    template="plotly_dark",
    labels={"num_of_obs": "Число наблюдений", "num_of_spectra": "Число спектров", "sci_value": "Ценность %"},
    height=550
)
fig.update_layout(
    margin=dict(l=0, r=0, b=0, t=20),
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
)
st.plotly_chart(fig, use_container_width=True)

# --- ТАБЛИЦА ТОПОВ ---
st.subheader("🏆 Объекты с наивысшим потенциалом")
top_list = df.sort_values(by='sci_value', ascending=False).head(15)
st.table(top_list[['denomination', 'number_mp', 'num_of_obs', 'num_of_spectra', 'sci_value']])
