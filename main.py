import cv2
import numpy as np
import imutils
import easyocr
import re
import psycopg2
import streamlit as st
from PIL import Image

st.set_page_config(page_title="ANPR Система", layout="wide")

def clean_and_fix_plate(raw_text):
    cleaned = re.sub(r'[^A-Za-z0-9]', '', raw_text).upper()
    cleaned = cleaned.replace("RUS", "")
    if len(cleaned) not in [8, 9]:
        return cleaned
    letter_to_digit = {
        'O': '0', 'D': '0', 'Q': '0',
        'B': '8', 'I': '1', 'L': '1', '|': '1',
        'Z': '2', 'S': '5', 'G': '9', 'T': '7'
    }
    digit_to_letter = {'0': 'O', '8': 'B', '3': 'E'}
    fixed_chars = []
    for i, char in enumerate(cleaned):
        is_letter_pos = i in (0, 4, 5)
        if is_letter_pos:
            if char.isdigit():
                char = digit_to_letter.get(char, char)
        else:
            if char.isalpha():
                char = letter_to_digit.get(char, char)
        fixed_chars.append(char)
    return "".join(fixed_chars)
#Сохранение в бд
def save_to_database(plate_text):
    try:
        conn = psycopg2.connect(
            dbname="II", user="postgres", password="142033", host="127.0.0.1", port="5432"
        )
        cursor = conn.cursor()
        cursor.execute("INSERT INTO recognitions (recognized_text) VALUES (%s)", (plate_text,))
        conn.commit()
        cursor.close()
        conn.close()
        return True, "Успешно сохранено в БД"
    except Exception as e:
        return False, f"Ошибка подключения к БД: {e}"

#Приоложение
st.title("Система распознавания автомобильных номеров")
st.markdown(
    "Загрузите фотографию автомобиля, алгоритм автоматически найдет номерной знак, исправит ошибки и запишет результат в базу данных.")

@st.cache_resource
def load_ocr():
    return easyocr.Reader(["en"])
reader = load_ocr()
#Боковая панель
st.sidebar.header("Настройки и Статус БД")
db_status_placeholder = st.sidebar.empty()

uploaded_file = st.sidebar.file_uploader("Выбрать изображение автомобиля...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    orig_img = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_filter = cv2.bilateralFilter(gray, 11, 15, 15)
    edges = cv2.Canny(img_filter, 50, 200)
    cont = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cont = imutils.grab_contours(cont)
    cont = sorted(cont, key=cv2.contourArea, reverse=True)
    pos = None
    for c in cont:
        approx = cv2.approxPolyDP(c, 10, True)
        if len(approx) == 4:
            pos = approx
            break
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Исходное изображение")
        st.image(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col2:
        st.subheader("Результат обработки")
        if pos is not None:
            mask = np.zeros(gray.shape, np.uint8)
            cv2.drawContours(mask, [pos], 0, 255, -1)
            (x, y) = np.where(mask == 255)
            (x1, y1) = (np.min(x), np.min(y))
            (x2, y2) = (np.max(x), np.max(y))
            img = cv2.rectangle(img, (y1, x1), (y2, x2), (0, 0, 255), 3)
            padding = 12
            h, w = gray.shape
            x1_pad = max(0, x1 - padding)
            x2_pad = min(h, x2 + padding)
            y1_pad = max(0, y1 - padding)
            y2_pad = min(w, y2 + padding)
            crop = gray[x1_pad:x2_pad, y1_pad:y2_pad]
            text = reader.readtext(crop)
            if len(text) > 0:
                text.sort(key=lambda block: block[0][0][0])
                raw_res = "".join([block[-2] for block in text])
                final_plate = clean_and_fix_plate(raw_res)
                #Отрисовка
                img = cv2.putText(img, final_plate, (y1, x1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.info(f"**Сырой текст от ИИ:** {raw_res}")

                if final_plate.strip() != "":
                    st.success(f"**Распознанный госномер (ГОСТ):** {final_plate}")

                    #Сохранение в БД
                    db_success, db_msg = save_to_database(final_plate)
                    if db_success:
                        db_status_placeholder.success(f"{final_plate} сохранен")
                    else:
                        db_status_placeholder.error("Ошибка записи")
                        st.error(db_msg)
                else:
                    st.warning("После очистки строка оказалась пустой. Запись отменена.")
            else:
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.warning("Текст на вырезанном фрагменте вообще не найден.")
        else:
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.error("Контур номерного знака на картинке не обнаружен.")
else:
    st.info("Пожалуйста, загрузите изображение через боковую панель для начала работы.")