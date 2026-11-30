import numpy as np
import streamlit as st
import pandas as pd
from sklearn import datasets
from sklearn.linear_model import LinearRegression


st.write(''' # Predicción de la eficiencia energética de una turbina eólica ''')
st.image("EOLICA.jpeg", caption="La energía eólica aprovecha la fuerza del viento para generar electricidad limpia (ODS 7).")

st.header('Datos de evaluación')

def user_input_features():
  # Entrada
  Velocidad_Viento_ms = st.number_input('Velocidad del viento (m/s):', min_value=0.0, max_value=40.0, value = 15.0, step = 0.5)
  Temperatura_Ambiente_C = st.number_input('Temperatura ambiente (°C):', min_value=-30.0, max_value=60.0, value = 20.0, step = 0.5)
  Presion_Atmosferica_hPa = st.number_input('Presión atmosférica (hPa):', min_value=900.0, max_value=1100.0, value = 1010.0, step = 1.0)

  user_input_data = {'Velocidad_Viento_ms': Velocidad_Viento_ms,
                     'Temperatura_Ambiente_C': Temperatura_Ambiente_C,
                     'Presion_Atmosferica_hPa': Presion_Atmosferica_hPa}

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

eolica =  pd.read_csv('Energia_eolica2.csv', encoding='latin-1')
X = eolica.drop(columns='Eficiencia_Energetica_kWh')
Y = eolica['Eficiencia_Energetica_kWh']

modelo = LinearRegression()
modelo.fit(X, Y)

prediction = modelo.predict(df)

st.subheader('Predicción')
st.write('Eficiencia energética esperada: ', round(prediction[0], 2), 'kWh')
