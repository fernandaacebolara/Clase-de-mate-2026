import numpy as np
import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


st.write(''' # Predicción de la temperatura de ciudades de México ''')
st.image("TEMPERATURA.jpg", caption="Temperatura promedio esperada en Acapulco, Acuña y Aguascalientes.")

st.header('Datos de evaluación')

meses = ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio',
         'Julio', 'Agosto', 'Septiembre', 'Octubre', 'Noviembre', 'Diciembre']

# Cargar y preparar los datos (solo ciudades de México, sin temperaturas vacías)
@st.cache_data
def cargar_datos():
  datos = pd.read_csv('AmericaTemperaturesByCity.csv', encoding='latin-1')
  datos = datos[datos['Country'] == 'Mexico'].dropna(subset=['AverageTemperature']).copy()
  datos['dt'] = pd.to_datetime(datos['dt'])
  datos['Year'] = datos['dt'].dt.year
  datos['Month'] = datos['dt'].dt.month
  # Combinación ciudad-mes: cada ciudad tiene su propio patrón estacional
  datos['CityMonth'] = datos['City'] + '_' + datos['Month'].astype(str)
  return datos

temp = cargar_datos()
ciudades = sorted(temp['City'].unique())

def user_input_features():
  # Entrada
  Month = st.selectbox('Mes:', options=list(range(1, 13)), format_func=lambda m: meses[m - 1])
  Year = st.number_input('Año:', min_value=1823, max_value=2100, value=2013, step=1)
  City = st.selectbox('Ciudad:', options=ciudades)

  user_input_data = {'Year': Year,
                     'Month': Month,
                     'City': City}

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

# Variables dummy de ciudad-mes (la temperatura es estacional y cada ciudad tiene su propio ciclo)
X = pd.get_dummies(temp[['Year', 'CityMonth']], columns=['CityMonth'], dtype=int)
Y = temp['AverageTemperature']

regresion = LinearRegression()
regresion.fit(X, Y)

# Dar al registro del usuario las mismas columnas que el modelo
df['CityMonth'] = df['City'] + '_' + df['Month'].astype(str)
df_dummies = pd.get_dummies(df[['Year', 'CityMonth']], columns=['CityMonth'], dtype=int)
df_dummies = df_dummies.reindex(columns=X.columns, fill_value=0)

prediction = regresion.predict(df_dummies)

st.subheader('Predicción')
st.write(f'La temperatura esperada en {df["City"][0]} para {meses[df["Month"][0] - 1]} de {df["Year"][0]} es de **{prediction[0]:.1f} °C**')
