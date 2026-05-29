import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

print("""
      -----------cargando DATASET-------------
      """)

df_total = pd.read_csv("dataset_pokemon.csv")
print(f"Registros cargados: {len(df_total)}")
print(df_total.head())


# ── PASO 2: Convertir texto a numeros ────────────────────────
# La neurona solo entiende numeros, no palabras como "fire" o "gana"

print("\n=== PASO 2: Convirtiendo texto a numeros ===")

le_tipo = LabelEncoder()
le_resultado = LabelEncoder()

# Aprender TODOS los tipos posibles (atacantes y defensores)
todos_los_tipos = pd.concat([df_total["tipo_atacante"], df_total["tipo_defensor"]])
le_tipo.fit(todos_los_tipos)

# Transformar columnas
df_total["tipo_atacante_enc"] = le_tipo.transform(df_total["tipo_atacante"])
df_total["tipo_defensor_enc"] = le_tipo.transform(df_total["tipo_defensor"])
df_total["resultado_enc"]     = le_resultado.fit_transform(df_total["resultado"])

print("Conversion de resultados:")
for i, res in enumerate(le_resultado.classes_):
    print(f"  {res} → {i}")


# ── PASO 3: Separar entradas (X) y objetivo (y) ──────────────
# X = lo que la neurona recibe como informacion
# y = lo que la neurona debe aprender a predecir

print("\n=== PASO 3: Separando X y y ===")

X = df_total[["tipo_atacante_enc", "tipo_defensor_enc"]]
y = df_total["resultado_enc"]

print(f"Entradas X: {X.shape}  ← filas y columnas recibe la neurona")
print(f"Objetivo y: {y.shape}  ← lo que debe predecir")


# ── PASO 4: Escalar los datos ─────────────────────────────────
# Pone todos los numeros en la misma escala
# sin esto un numero grande pesaria injustamente mas

print("\n=== PASO 4: Escalando datos ===")

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

print("Datos escalados correctamente")


# ── PASO 5: Dividir en entrenamiento y prueba ─────────────────
# 80% para aprender, 20% para evaluar

print("\n=== PASO 5: Dividiendo dataset ===")

X_train, X_test, y_train, y_test = train_test_split(
    X_escalado, y,
    test_size=0.1,
    random_state=42
)

print(f"Datos de entrenamiento: {len(X_train)} enfrentamientos")
print(f"Datos de prueba:        {len(X_test)} enfrentamientos")


# ── PASO 6: Crear y entrenar el perceptron ────────────────────
# hidden_layer_sizes=(4,) = una capa oculta con 4 neuronas
# max_iter = cuantas veces repasa los datos para aprender

print("\n=== PASO 6: Entrenando el Perceptron ===")

perceptron = MLPClassifier(
    hidden_layer_sizes=(4,),
    max_iter=1000,
    random_state=42
)

perceptron.fit(X_train, y_train)
print("Entrenamiento completado")


# ── PASO 7: Evaluar que tan bien aprendio ────────────────────

print("\n=== PASO 7: Evaluacion del modelo ===")

precision = perceptron.score(X_test, y_test)
print(f"Precision: {precision * 100:.1f}%")

y_predicho = perceptron.predict(X_test)
print("\nReporte detallado:")
print(classification_report(y_test, y_predicho, labels=perceptron.classes_, target_names=le_resultado.classes_, zero_division=0))


# ── PASO 8: Grafico de aprendizaje ───────────────────────────
# Muestra como fue bajando el error mientras aprendia

print("\n=== PASO 8: Grafico de aprendizaje ===")

plt.figure(figsize=(8, 4))
plt.plot(perceptron.loss_curve_, color="#00e5ff", linewidth=2)
plt.title("Curva de aprendizaje del Perceptron")
plt.xlabel("Iteraciones (cuantas veces repaso los datos)")
plt.ylabel("Error (mientras menor, mejor aprendio)")
plt.tight_layout()
plt.savefig("curva_aprendizaje.png", dpi=120)
plt.show()

print("Mientras la curva baja → el perceptron esta aprendiendo")


# ── PASO 9: Prediccion con datos nuevos ──────────────────────
# Probamos con un enfrentamiento que la neurona nunca vio

print("\n=== PASO 9: Prediccion nueva ===")
print("Pregunta: fire vs water, quien gana?")

# Convertir los tipos a numeros usando el mismo codificador
tipo_atacante_nuevo = le_tipo.transform(["fire"])[0]
tipo_defensor_nuevo = le_tipo.transform(["water"])[0]

nuevo = scaler.transform(pd.DataFrame([[tipo_atacante_nuevo, tipo_defensor_nuevo]], 
                        columns=["tipo_atacante_enc", "tipo_defensor_enc"]))
prediccion_enc = perceptron.predict(nuevo)
prediccion     = le_resultado.inverse_transform(prediccion_enc)

probabilidades = perceptron.predict_proba(nuevo)[0]

print(f"\nResultado predicho: {prediccion[0].upper()}")
print("\nProbabilidades:")
for clase, prob in zip(le_resultado.classes_, probabilidades):
    barra = "█" * int(prob * 20)
    print(f"  {clase:6} → {prob*100:5.1f}% {barra}")